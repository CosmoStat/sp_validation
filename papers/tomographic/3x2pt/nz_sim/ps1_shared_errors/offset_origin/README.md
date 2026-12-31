# Why PS1 3pi stack coordinates are 0.2 arcsec off Gaia

Two causes: the headers are half a pixel off on each axis, and the images are tied to 2MASS positions without the motion of the stars since then.

1. `pick.py` draws one skycell per 6 degrees of RA (|b| > 15). `img.sh SKYCELL` fetches the first 25 MB of the i stack, about a third of its rows; `cat.sh SKYCELL RA DEC` fetches Gaia DR3 and 2MASS. Set `ca.pem` to a certificate bundle if IRSA is refused.
2. `offs.py SKYCELL...` writes star-image minus Gaia at the image epoch, and 2MASS minus Gaia at the same epoch, both in pixels. `offs.py test` checks the centers on synthetic stars.
3. `score.py` compares fixed predictions with the measured offsets; `loss.py` turns them into lost light; both read the star tables of `../measure.py` from `../run21/out`.
4. `pole.py` separates a pixel shift from a sky shift with skycells of projection cell 2643 (list in `pole.txt`: skycell, RA, Dec).

**To correct positions:** add (+0.45, +0.70) pixel to the (x, y) that astropy returns from the stack header, or better, the median offset of the stars in each image.
