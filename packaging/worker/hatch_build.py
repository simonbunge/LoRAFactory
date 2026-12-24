"""Package the shared Python modules without the server's browser assets."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class WorkerBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        source = Path(self.root).resolve().parents[1] / "lorafactory"
        if not (source / "workers.py").is_file():
            raise ValueError(
                "Build the worker wheel from the LoRAFactory source checkout"
            )
        for path in sorted(source.rglob("*.py")):
            if "__pycache__" not in path.parts:
                build_data["force_include"][str(path)] = (
                    Path("lorafactory") / path.relative_to(source)
                ).as_posix()
