# Thermal

Topolux turns radiometric thermal images into a georeferenced temperature
map in degrees Celsius. Enable it with:

```toml
[thermal]
enabled = true
emissivity = 0.95   # optional: overrides the value stored in the images
```

## Inputs

| Images | How they are read |
|--------|-------------------|
| FLIR radiometric JPEG (R-JPEG) | Raw sensor values and the camera's Planck constants come from the file; temperatures follow the FLIR model with the object parameters below. |
| Float TIFF | Values are degrees Celsius. |
| 16-bit integer TIFF | Values are centikelvin (`0.01 * value - 273.15`); `0` is no data. Set `tiff_scale` and `tiff_offset` for other encodings. |

DJI thermal cameras (H20T, M2EA, M30T, M3T and others) write their own
radiometric JPEG format, which only DJI's thermal SDK can decode. Convert
those images to temperature TIFFs with DJI's own tool first and give the
TIFFs to Topolux; keep the EXIF GPS tags, or supply a positions file.

## How it works

1. The import stage converts every image to temperatures and writes 8-bit
   copies with one temperature stretch for the whole flight under
   `import/sfm_images`. Cameras rescale their palette image per frame, which
   makes the same surface look different between images; one stretch keeps
   it the same, so SfM matches better.
2. SfM, the bundle adjustment and the DSM run on those copies as usual.
3. The `thermal` stage reads the temperatures again and renders them with
   the true-ortho kernel on the DSM into one float band. Overlapping images
   are blended, not averaged with no-data, and occluded cells are left to
   images that see them.

## Object parameters

The FLIR model removes the radiation reflected by the surface, the
atmosphere between camera and surface and an optional window. The values
stored in the images are used unless a key overrides them:

| Key | Meaning |
|-----|---------|
| `emissivity` | Surface emissivity, 0 to 1 (vegetation and soil 0.95 to 0.98, bare metal much lower). |
| `distance` | Camera to surface distance in metres, usually the flight height. |
| `reflected_temperature` | Apparent temperature of the surroundings reflected by the surface, deg C. |
| `atmosphere_temperature` | Air temperature, deg C. |
| `humidity` | Relative humidity as a fraction, 0 to 1. |

A lower emissivity makes surfaces warmer than the reflected temperature read
warmer still, and colder surfaces read colder.

## Other keys

| Key | Default | Meaning |
|-----|---------|---------|
| `tiff_scale`, `tiff_offset` | see above | TIFF value to deg C: `value * scale + offset`. |
| `resolution` | ortho resolution | Cell size of the temperature map in metres. |
| `image_scale` | `1.0` | Images are averaged down to this scale before rendering. |
| `preview_range` | 2nd to 98th percentile | `[low, high]` deg C of the preview colours. |

`[thermal]` and `[multispectral]` cannot both be enabled in one project.

## Outputs (`thermal/`)

- `temperature.tif`: float32 GeoTIFF, deg C, NaN where no image covers the surface.
- `temperature_preview.png`: colour preview.
- `metrics.json`: range, mean, coverage, images used and the conversion that was applied.
