# Multispectral

Cameras such as the MicaSense RedEdge and Altum, the DJI Phantom 4
Multispectral and the Mavic 3 Multispectral write one image per band for
each exposure. With `[multispectral] enabled = true` Topolux

1. groups the band images of each exposure (a *capture*) by file name, for
   example `IMG_0042_1.tif` ... `IMG_0042_5.tif` or `DJI_..._0042_MS_NIR.TIF`,
   and reads the band of each image from its XMP (`Camera:BandName`);
2. runs Structure from Motion on one reference band, from 8-bit copies of
   its images (`reference_band`, default Green, else NIR);
3. converts every band image to reflectance (radiometric calibration);
4. aligns each band to the reference band of its capture;
5. renders a reflectance map with the true-ortho method on the surface
   model, one float band per spectral band, and index maps.

The other outputs (DSM, RGB-style ortho of the reference band, report) are
made as usual.

```toml
[multispectral]
enabled = true
panel_images = ["images/0000SET/000/IMG_0000_1.tif"]   # any band image of the panel capture
panel_reflectance = { Blue = 0.49, Green = 0.49, Red = 0.49, RedEdge = 0.49, NIR = 0.49 }
indices = ["ndvi", "ndre", "gndvi"]
custom_indices = { mcari = "((RedEdge - Red) - 0.2 * (RedEdge - Green)) * (RedEdge / Red)" }
```

## Radiometric calibration

Each band image becomes a calibrated value

    value = vignetting(x, y) * row(y) * a1 * p_cam * (DN - black) / 2^bits / (gain * exposure)

from its metadata: black level, exposure time and ISO gain (EXIF), the
vignetting model (MicaSense `VignettingPolynomial` or DJI `VignettingData`),
MicaSense `RadiometricCalibration` and DJI `SensorGainAdjustment`. Saturated
pixels are left out. Reflectance is

    reflectance = k_band * value / irradiance

where `irradiance` is the sunlight sensor reading of the image
(`irradiance = true`) and `k_band` comes from the calibration panel: list
any band image of the panel capture in `panel_images` (the panel must fill
the image centre) and give the panel's reflectance per band, from its
certificate. Panel captures are left out of the reconstruction. Without a
panel `k_band` is pi, which is right for cameras that report radiance and
irradiance in matching units (MicaSense) and only approximate for others;
use a panel for absolute values.

## Band alignment

The bands come from separate lenses, so their images are offset by a few
pixels. Topolux measures the offset of each band to the reference band by
phase correlation of gradient images, as the median over a sample of
captures, and with `align = "capture"` (default) refines it for each
capture where the match is clear. `align = "rig"` uses one offset per band;
`align = "none"` none.

## Indices

Built in: `ndvi`, `ndre`, `gndvi`, `savi`, `osavi`, `lci`, `ndwi`. Your own
go in `custom_indices` as formulas of band names (`Blue`, `Green`, `Red`,
`RedEdge`, `NIR`), numbers, `+ - * / **` and `sqrt`, `abs`, `log`, `exp`,
`min`, `max`. Indices that need a band the camera lacks are skipped with a
warning.

## Outputs (`reflectance/`)

| File | Content |
|------|---------|
| `reflectance.tif` | Float32 GeoTIFF, one band per spectral band in the order of `metrics.json`; NaN = no data. |
| `ndvi.tif`, ... | Float32 index maps. |
| `ndvi_preview.png`, ... | Colour previews (red low, green high). |
| `metrics.json` | Bands, calibration mode, panel factors, band offsets, index ranges. |

## Statistics per field and application maps

The index maps work with the drawn or imported field boundaries: mean,
lowest, highest and spread of NDVI or any other index inside each polygon,
and variable-rate application maps in zones with a rate per zone, written to
Shapefile for the machine:

```
topolux vector import fields.kml --name Fields -c survey
topolux vector stats Fields --index ndvi --save -c survey
topolux vector rx Fields --index ndvi --zones 3 --rates 120,100,80 --out rx.shp -c survey
```

See [vector digitizing](digitize.md).

## Options

| Key | Default | Meaning |
|-----|---------|---------|
| `enabled` | `false` | Multispectral processing. |
| `reference_band` | `"auto"` | Band for SfM. |
| `bands` | all | Bands in the reflectance map. |
| `panel_images`, `panel_reflectance` | | Calibration panel, see above. |
| `irradiance` | `true` | Divide by the sunlight sensor reading. |
| `vignetting` | `true` | Vignetting correction from the metadata. |
| `align` | `"capture"` | `capture`, `rig` or `none`. |
| `indices`, `custom_indices` | `ndvi, ndre, gndvi` | Index maps. |
| `resolution` | ortho resolution | Cell size (m). |
| `image_scale` | 1.0 | Band images are averaged down to this scale first. |
