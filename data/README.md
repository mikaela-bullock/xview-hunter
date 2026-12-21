# data/ (git-ignored)

xView needs free registration, so it is downloaded by hand from the xView site, not by script.

Expected layout once downloaded:

```
data/
  raw/
    train_images/        # xView .tif images
    xView_train.geojson  # labels
  processed/             # tiles + YOLO labels, written by scripts/
```

xView is licensed CC BY-NC-SA 4.0: fine for a portfolio, but do not commit or re-host the images.
