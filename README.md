# `render-pd-knot`

A Python program for drawing knots and links automatically from their [PD code presentations](https://katlas.org/wiki/Planar_Diagrams) using PyTorch and Matplotlib.

$3_1$|$4_1$|$10_{161}$|L4a1|L11n427
---|---|---|---|---
![](examples/3_1.svg)|![](examples/4_1.svg)|![](examples/10_161.svg)|![](examples/L4a1.svg)|![](examples/L11n427.svg)

It can handle large links, although output quality may suffer. For example, a random 52-crossing link:

<img src="examples/random_52.svg" width="400px">

### CLI Example

Render the trefoil to an SVG:
```
./render-pd-knot.py -s 3_1 -o trefoil.svg
```

The same thing but from a PD code:
```
./render-pd-knot.py -p "1,4,2,5;3,6,4,1;5,2,6,3" -o trefoil.svg
```

### Notebook Example

Render a random link with GPU acceleration:
```python
>>> import snappy, render_pd_knot
>>> link = snappy.random_link(50)
>>> emb = render_pd_knot.find_embedding(link.PD_code(), device='cuda')
>>> render_pd_knot.render_to_figure(emb)
```

### Usage

```
usage: render-pd-knot [-h] (-p PD_CODE | -s SNAPPY) (-f FORMAT | -o OUTPUT) [-b BACKGROUND] [-c COLORS] 
                      [-q] [-l LINE_WIDTH] [-i ITERS][-r RATE] [-a ANNEAL] [-d] [-g GPU]

Render a knot or link specified by a planar diagram code.

options:
  -h, --help            show this help message and exit
  -p PD_CODE, --pd-code PD_CODE
                        Specify a link as a planar diagram code, formatted like a,b,c,d;e,f,g,h;... etc.
  -s SNAPPY, --snappy SNAPPY
                        Lookup a link using SnapPy. Can pass a name (e.g 'L6a4', '10_161'), 
                        or a DT code (e.g 'DT: [(4,6,2)]').
  -f FORMAT, --format FORMAT
                        The image format to output.
  -o OUTPUT, --output OUTPUT
                        Output file name for the image.
  -b BACKGROUND, --background BACKGROUND
                        The background color for the image.
  -c COLORS, --colors COLORS
                        Colors to use for each component. Can be a single string or a comma-separated list.
  -q, --quiet           Do not display a progress bar.
  -l LINE_WIDTH, --line-width LINE_WIDTH
                        Line width for each strand.
  -i ITERS, --iters ITERS
                        The number of gradient descent iterations to use.
  -r RATE, --rate RATE  The initial learning rate to use.
  -a ANNEAL, --anneal ANNEAL
                        The learning rate annealing factor.
  -d, --double          Use double precision floats, this is helpful for larger links.
  -g GPU, --gpu GPU     Specify a torch backend to use (e.g 'cuda')
```

## Why did you make this?

There are comparatively few tools for drawing knots directly from a non-embedded description, and those that do exist are mostly either not automatic (e.g [Knottingham](https://github.com/lennart-finke/knottingham)), require non-free software (e.g [KnotTheory](https://katlas.org/wiki/The_Mathematica_Package_KnotTheory%60)), or do not accept input in a convenient format (e.g [KnotPlot](https://knotplot.com/)). The [SnapPy](https://snappy.computop.org/spherogram.html) Python package does have support via its `Link.view` method, but it creates grid drawings, which is not the aesthetic I was going for. 

## How does it work?

The method is based on a rather beautiful result from Robert G. Scharein's thesis (the author of KnotPlot). In [Chapter 6, Theorem 1](https://knotplot.com/thesis/thesis_letter.pdf) it is shown that if you take the 4-regular graph associated with a link diagram and expand each vertex into a square of four vertices, the resulting graph is 3-connected. This graph can easily be constructed from a combinatorial description like a DT or PD code. Whitney's uniqueness theorem then guarantees that this graph has an essentially unique planar embedding (up to homeomorphism). This proves that a PD or DT code is sufficient to capture a link diagram faithfully. 

On the other hand, if we find a planar embedding of the graph, then we can use it to draw the link. We do this using Tutte's spring embedding theorem, which says that if you model a planar graph as a network of springs, and fix the vertices of one face, then the equilibrium position of the springs gives a planar embedding of the graph. This equilibrium can be found be solving a system of linear equations. The problem with this is that it frequently produces embeddings with extremely small faces. For example, on the center right of the following graph:

<img src="examples/debug_0.svg" width="300px">

To fix this, we use a weighted version of spring embedding due to Hopcroft and Kahn, and optimize the weights to maximize the size of the square faces that represent crossings. We measure this via the size of the largest circle that can be inscribed inside each face at its centroid. The optimization is done via gradient descent with PyTorch. Here's the same graph as before after optimization, showing the inscribed circles:

<img src="examples/debug_1.svg" width="300px">

Given this embedding, we will draw the strands along the edges connecting square faces, and have them cross inside the square faces at the centroid. To do this, we can assign the strands tangent vectors at the corners of each square face, and at the centroids:

<img src="examples/debug_2.svg" width="300px">

We then connect these tangent vectors with cubic Bezier splines. However, to ensure that the splines don't intersect, we divide each square face into quadrants, and force the control points of each spline to lie in a unique quadrant; the convex hull property of Bezier curves guarantees they do not cross. For example, the quadrants are shown here in green, and the Bezier control points in red:

<img src="examples/debug_3.svg" width="300px">

Finally we render the splines for the crossings and straight line segments to connect them, except for those lying on the outer face, which are connected with circular arcs:

<img src="examples/debug_4.svg" width="300px">