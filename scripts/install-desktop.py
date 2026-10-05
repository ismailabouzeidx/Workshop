"""Register the checkout's native application in the current user's Linux launcher."""

import os
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    applications = (
        Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "applications"
    )
    applications.mkdir(parents=True, exist_ok=True)
    destination = applications / "workshop.desktop"
    executable = str(root / "workshop").replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    destination.write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Workshop\n"
        "Comment=Robot simulation editor\n"
        f'Exec="{executable}"\n'
        f"Icon={root / 'resources/workshop.svg'}\n"
        "Terminal=false\n"
        "Categories=Development;Science;\n"
        "StartupNotify=true\n"
        "StartupWMClass=Workshop\n"
    )
    print(f"Installed {destination}")


if __name__ == "__main__":
    main()
