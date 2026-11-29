# XXMI Tools

A Blender add-on to import and export mod files for the supported games.

## Installation

Download the latest release from [releases](https://github.com/Satan1c/XXMITools/releases), in Blender and go to `Edit > Preferences > Add-ons` and click on `Install...` and select the downloaded `.zip` file.
Make sure it is enabled after installing it. Disable old versions of the plugin and restart blender to ensure the add-on is loaded correctly

Done! You can now use XXMI Tools in Blender.

## Development Version

To test the development version of this blender plugin you must clone this repository

```bash
gh repo clone Satan1c/XXMITools -- --branch satan1c
```

Recommended VSCode plugin: <https://marketplace.visualstudio.com/items?itemName=JacquesLucke.blender-development>

## Releases

Bump `bl_info["version"]` in `__init__.py` and push to `satan1c`. GitHub Actions publishes the installable ZIP under the `satan1c-v<version>` tag, which the Blender updater uses.

To import a dump from ZZMI's GUI collector, choose **XXMI Dump (.fmt, .txt)** and select the component's `.fmt`. Keep the matching `-vb.buf` and `-ib.buf` files next to it.
