# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Hermetic launcher checks: Docker, Conda, GPU tools, and builds are mocked."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")


def definitions(path):
    source = path.read_text().rsplit('\nif [[ "${1:-}" == "__inside_container" ]]; then', 1)[0]
    # macOS ships Bash 3.2, whose nounset rejects initialized empty arrays.
    # Target GPU hosts use modern Bash; keep its normal strict mode there.
    version = subprocess.check_output([BASH, "-c", "echo ${BASH_VERSINFO[0]}"], text=True)
    if int(version) < 4:
        source = source.replace("set -Eeuo pipefail", "set -Eeo pipefail")
        source = source.replace("  set -u\n", "  set +u\n")
    return source


def executable(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents)
    path.chmod(0o755)
    return path


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="scada-launcher-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        (self.repo / "dependencies.yaml").write_text("dependencies: []\n")
        executable(self.repo / "build.sh", '#!/bin/sh\nexit 0\n')
        self.dataset = self.root / "customer data"
        self.dataset.mkdir()
        self.cuda = self.root / "custom cuda"
        executable(self.cuda / "bin/nvcc", '#!/bin/sh\nexit 0\n')
        self.nsys = self.root / "nsight"
        executable(self.nsys / "bin/nsys", '#!/bin/sh\nexit 0\n')
        self.bin = self.root / "mock-bin"
        self.docker_log = self.root / "docker.jsonl"
        self.actions = self.root / "actions"
        self.env = dict(os.environ, MOCK_DOCKER_LOG=str(self.docker_log),
                        MOCK_ACTION_LOG=str(self.actions), PARALLEL_LEVEL="1")
        self.env["PATH"] = str(self.bin) + os.pathsep + self.env["PATH"]
        executable(self.bin / "docker", '''#!/usr/bin/env python3
import json, os, sys
with open(os.environ['MOCK_DOCKER_LOG'], 'a') as log:
    log.write(json.dumps(sys.argv[1:]) + '\\n')
sys.exit(1 if sys.argv[1:3] == ['container', 'inspect'] else 0)
''')
        executable(self.bin / "realpath", '''#!/usr/bin/env python3
from pathlib import Path
import sys
print(Path(sys.argv[-1]).resolve(strict=True))
''')

    def run_script(self, script, arguments=(), env=None):
        return subprocess.run([BASH, str(script), *map(str, arguments)],
                              env=env or self.env, text=True, capture_output=True)

    def host_script(self, architecture):
        source = definitions(SCRIPTS / f"run_rapids_ci_{architecture}.sh")
        # Only host prerequisites are substituted: actual SCADA paths and TTY
        # access do not exist in this CPU-only test environment.
        source, count = re.subn(r'  local -a required_scada_paths=\(.*?\n  \)',
                               '  local -a required_scada_paths=("$cuda_root")',
                               source, flags=re.S)
        self.assertEqual(count, 1)
        source = source.replace('  [[ -t 0 && -t 1 ]] || die "This launcher requires an interactive terminal"', ':')
        arch = "aarch64" if architecture == "arm64" else "x86_64"
        script = self.root / f"host-{architecture}.sh"
        script.write_text(source + f'\nuname() {{ printf "%s\\n" {arch}; }}\nhost_main "$@"\n')
        return script

    def host_arguments(self):
        return ["-r", self.repo, "-d", self.repo / "dependencies.yaml",
                "--cuda-root", self.cuda, "--nsys-root", self.nsys, "--no-shell"]

    def docker_calls(self):
        if not self.docker_log.exists():
            return []
        return [json.loads(line) for line in self.docker_log.read_text().splitlines()]

    def test_dataset_forms_mount_spaces_and_platforms_with_and_without_pull(self):
        for arch, platform in [("arm64", "linux/arm64"), ("x86", "linux/amd64")]:
            script = self.host_script(arch)
            for form in [["-a", self.dataset], ["--appl-dataset-dir", self.dataset],
                         [f"--appl-dataset-dir={self.dataset}"]]:
                for pull in [True, False]:
                    with self.subTest(arch=arch, form=form, pull=pull):
                        self.docker_log.write_text("")
                        args = self.host_arguments() + form + ([] if pull else ["--no-pull"])
                        result = self.run_script(script, args)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        calls = self.docker_calls()
                        pulls = [call for call in calls if call[0] == "pull"]
                        self.assertEqual(len(pulls), int(pull))
                        if pull:
                            self.assertEqual(pulls[0][1:3], ["--platform", platform])
                        run = next(call for call in calls if call[0] == "run")
                        self.assertEqual(run[run.index("--platform") + 1], platform)
                        self.assertIn(f"{self.dataset}:/datasets", run)
                        self.assertIn(f"RAPIDS_CUDA_ROOT={self.cuda}", run)

    def test_missing_empty_and_nonexistent_dataset_paths_fail_before_docker(self):
        for arch in ["arm64", "x86"]:
            script = self.host_script(arch)
            for form in [[], ["--appl-dataset-dir="], ["-a", self.root / "absent"],
                         ["-a", self.repo / "dependencies.yaml"]]:
                with self.subTest(arch=arch, form=form):
                    self.docker_log.write_text("")
                    result = self.run_script(script, self.host_arguments() + form)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertEqual(self.docker_calls(), [])

    def container_script(self, architecture):
        conda = self.root / "conda"
        environment = self.root / "environment"
        environment.mkdir(exist_ok=True)
        executable(conda / "bin/mamba", '#!/bin/sh\nexit 0\n')
        activate = conda / "etc/profile.d/conda.sh"
        activate.parent.mkdir(parents=True, exist_ok=True)
        activate.write_text('''conda() {
  printf 'conda %s\\n' "$*" >> "$MOCK_ACTION_LOG"
  if [[ "$1" == activate ]]; then export CONDA_PREFIX="$MOCK_CONDA_PREFIX"; fi
}
''')
        executable(self.repo / "build.sh", '''#!/bin/sh
printf 'build %s\\n' "$*" >> "$MOCK_ACTION_LOG"
if [ "${MOCK_BUILD_FAIL:-0}" = 1 ] && [ "$1" != clean ]; then exit 42; fi
mkdir -p "$CONDA_PREFIX/lib"
touch "$CONDA_PREFIX/lib/libwholegraph.so"
''')
        executable(self.bin / "bash", '''#!/bin/sh
printf 'shell CUDA_HOME=%s CUDACXX=%s toolkit=%s PATH=%s\\n' "$CUDA_HOME" "$CUDACXX" "$CUDAToolkit_ROOT" "$PATH" >> "$MOCK_ACTION_LOG"
''')
        source = definitions(SCRIPTS / f"run_rapids_ci_{architecture}.sh")
        for old, new in [("/opt/conda", conda), ("/workspace", self.repo),
                         ("/var/lib/rapids-smoke", self.root / "state"),
                         ("/tmp/", str(self.root) + "/tmp/")]:
            source = source.replace(old, str(new))
        (self.root / "tmp").mkdir(exist_ok=True)
        script = self.root / f"container-{architecture}.sh"
        script.write_text(source + '''
rapids-dependency-file-generator() {
  printf 'generator\\n' >> "$MOCK_ACTION_LOG"
  printf 'name: fixture\\ndependencies:\\n  - pip\\n'
}
rapids-mamba-retry() { printf 'mamba %s\\n' "$*" >> "$MOCK_ACTION_LOG"; }
nvidia-smi() { :; }
dpkg-query() { printf 'install ok installed\\n'; }
apt() { printf 'apt %s\\n' "$*" >> "$MOCK_ACTION_LOG"; }
cmake() { printf 'cmake fixture\\n'; }
ninja() { :; }
python() {
  if [[ "$1" == -c ]]; then printf '3.14.0\\n';
  elif [[ "$1" == - ]]; then
    shift
    printf 'smoke %s\\n' "$*" >> "$MOCK_ACTION_LOG"
    cat >/dev/null
  fi
}
inside_container "$@"
''')
        env = dict(self.env, RAPIDS_FILE_KEY="all", RAPIDS_MATRIX="py=3.14;require_gpu=true",
                   RAPIDS_ENV_NAME="fixture", RAPIDS_CUDA_ROOT=str(self.cuda),
                   MOCK_CONDA_PREFIX=str(environment), KEEP_SHELL="0")
        return script, env

    def check_restart(self, arch, fail=False):
        script, env = self.container_script(arch)
        if fail:
            env["MOCK_BUILD_FAIL"] = "1"
        result = self.run_script(script, env=env)
        self.assertEqual(result.returncode, 42 if fail else 0, result.stderr)
        initial = self.actions.read_text()
        self.assertIn("generator", initial)
        self.assertIn("build libwholegraph", initial)
        if not fail:
            smoke = next(line.split()[1:] for line in initial.splitlines()
                         if line.startswith("smoke "))
            self.assertIn("pylibcugraph", smoke)
            self.assertNotIn("cugraph", smoke)
            self.assertNotIn("cuml", smoke)
        self.assertTrue((self.root / "state/environment-ready").exists())
        self.assertEqual((self.root / "state/build-complete").exists(), not fail)
        self.actions.write_text("")
        result = self.run_script(script, env=env)
        self.assertEqual(result.returncode, 2 if fail else 0, result.stderr)
        self.assertNotIn("build ", self.actions.read_text())
        self.assertNotIn("shell ", self.actions.read_text())
        self.actions.write_text("")
        env["KEEP_SHELL"] = "1"
        result = self.run_script(script, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        resumed = self.actions.read_text()
        self.assertIn("conda activate fixture", resumed)
        for unwanted in ["generator", "mamba", "build ", "apt "]:
            self.assertNotIn(unwanted, resumed)
        self.assertIn(f"shell CUDA_HOME={self.cuda}", resumed)
        self.assertIn(f"CUDACXX={self.cuda}/bin/nvcc", resumed)
        self.assertIn(f"toolkit={self.cuda}", resumed)
        self.assertIn(f"PATH={self.cuda}/bin:", resumed)
        rc = (self.root / "tmp/rapids-smoke-shell.bashrc").read_text()
        self.assertIn("configure_inside_build_environment", rc)

    def test_arm_first_build_and_restart(self):
        self.check_restart("arm64")

    def test_x86_first_build_and_restart(self):
        self.check_restart("x86")

    def test_arm_restart_after_build_failure(self):
        self.check_restart("arm64", fail=True)

    def test_x86_restart_after_build_failure(self):
        self.check_restart("x86", fail=True)


if __name__ == "__main__":
    unittest.main()
