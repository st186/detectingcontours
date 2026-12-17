# Outlining tools in a photo

Finds hand tools laid on a sheet of paper and draws an outline around each one. It uses classical image processing with OpenCV, with no trained model.

![Left: a photo of eight tools on paper. Right: the same tools, each outlined in pink](docs/result.jpg)

*Real output for `efire1.jpg`. The green corner marks the point the script treats as background.*

## How it works

1. **Find the paper:** detect edges and keep the largest four-sided shape.
2. **Straighten it:** correct the perspective, so the paper is seen from directly above.
3. **Remove the background:** flood-fill the paper from its top-left corner.
4. **Separate the tools:** group the remaining pixels, and drop groups that are too small or too large.
5. **Outline each one:** thicken the shape slightly and draw its contour.

## Run it

```bash
pip install opencv-contrib-python imutils scikit-image numpy
python main.py --image efire1.jpg
```

It opens a window for each step. Press any key to move on.

## Where it struggles

Results depend heavily on the photo:

| Photo | What happens |
|---|---|
| `efire1.jpg` | Finds all eight tools |
| `image.jpg` | Finds all seven, plus a false outline along the edge |
| `april_white.jpg` | Finds nothing |
| `img2.jpg` | Stops with an error, because it finds no four-sided sheet |

- The top-left corner of the paper must be empty, because that is where the background fill starts.
- Shadows can be picked up as part of a tool. `rmv_shadow.py` and `removingshadows.py` are experiments in separating them, and are not used by `main.py`.

## Credits

Steps 1 and 2 follow the PyImageSearch tutorial on building a [document scanner](https://pyimagesearch.com/2014/09/01/build-kick-ass-mobile-document-scanner-just-5-minutes/).
