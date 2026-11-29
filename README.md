# XXMI Tools

A Blender add-on to import and export mod files for the supported games.

## Installation

Download the ZIP for your Blender version from the [latest release](https://github.com/Satan1c/XXMITools/releases/latest).

| Blender version | ZIP | Install in Blender |
| --- | --- | --- |
| 4.2 and newer | `xxmitools-<version>.zip` | Preferences → Get Extensions → Install from Disk |
| 3.6 through 4.1 | `xxmitools-<version>-legacy.zip` | Preferences → Add-ons → Install |

Disable the legacy copy before enabling the extension if both are installed.

## Development Version

To test the development version of this blender plugin you must clone this repository

```bash
gh repo clone Satan1c/XXMITools -- --branch satan1c
```

Recommended VSCode plugin: <https://marketplace.visualstudio.com/items?itemName=JacquesLucke.blender-development>

## Releases

Bump the version in both `blender_manifest.toml` and `__init__.py` and push to `satan1c`. GitHub Actions publishes both ZIPs under the `satan1c-v<version>` tag. The updater selects the ZIP for the installed format.

To import a dump from ZZMI's GUI collector, choose **XXMI Dump (.fmt, .txt)** and select the component's `.fmt`. Keep the matching `-vb.buf` and `-ib.buf` files next to it.
