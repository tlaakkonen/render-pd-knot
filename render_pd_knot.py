#!/usr/bin/env python3

if __name__ == "__main__":
    import argparse
    import sys
    import pathlib

    # Parse args up here so we can validate before imports need to happen
    parser = argparse.ArgumentParser('render-pd-knot', description='Render a knot or link specified by a planar diagram code.')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('-p', '--pd-code', help="Specify a link as a planar diagram code, formatted like a,b,c,d;e,f,g,h;... etc.")
    group.add_argument('-s', '--snappy', help="Lookup a link using SnapPy. Can pass a name (e.g 'L6a4', '10_161'), or a DT code (e.g 'DT: [(4,6,2)]').")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('-f', '--format', help="The image format to output.")
    group.add_argument('-o', '--output', help="Output file name for the image.")
    parser.add_argument('-b', '--background', help="The background color for the image.", default="none")
    parser.add_argument('-c', '--colors', help="Colors to use for each component. Can be a single string or a comma-separated list.")
    parser.add_argument('-q', '--quiet', help="Do not display a progress bar.", action='store_true')
    parser.add_argument('-l', '--line-width', help="Line width for each strand.", default="2")
    parser.add_argument('-i', '--iters', help="The number of gradient descent iterations to use.", default="1000")
    parser.add_argument('-r', '--rate', help="The initial learning rate to use.", default="0.1")
    parser.add_argument('-a', '--anneal', help="The learning rate annealing factor.", default="0.4")
    parser.add_argument('-d', '--double', help="Use double precision floats, this is helpful for larger links.", action='store_true')
    parser.add_argument('-g', '--gpu', help="Specify a torch backend to use (e.g 'cuda')")
    args = parser.parse_args()

    # Do this up here also for quick feedback if snappy can't find the link
    if args.pd_code is not None:
        pd = [[int(c.strip()) for c in cr.strip().split(',')] for cr in args.pd_code.split(';')]
    elif args.snappy is not None:
        import snappy
        link = snappy.Link(args.snappy)
        pd = link.PD_code()

    if args.output is not None:
        format = pathlib.Path(args.output).suffix[1:]
    elif args.format is not None:
        format = args.format

import networkx as nx
import numpy as np
import torch
import dataclasses
import io

### Finding Embeddings:

# Create the quad graph from a PD code:
def pd_to_quad(pd: list[list[int]]):
    g = nx.Graph()
    n = 0
    # Store the endpoints of edges which we haven't finalized yet
    epts = {}
    for a, b, c, d in pd:
        # Add a quad for each crossing:
        g.add_nodes_from([n,n+1,n+2,n+3])
        g.add_edges_from([(n, n+1), (n+1, n+2), (n+2, n+3), (n, n+3)], label="X")

        # Add edges to each segment of the crossing, or save the node id if we haven't seen
        # the other end of the edge yet:
        if a in epts: g.add_edge(min(epts[a], n), max(epts[a], n), label='E')
        else: epts[a] = n
        if b in epts: g.add_edge(min(epts[b], n+1), max(epts[b], n+1), label='E')
        else: epts[b] = n+1
        if c in epts: g.add_edge(min(epts[c], n+2), max(epts[c], n+2), label='E')
        else: epts[c] = n+2
        if d in epts: g.add_edge(min(epts[d], n+3), max(epts[d], n+3), label='E')
        else: epts[d] = n+3
        n += 4
    return g

# Find a complete set of facial cycles in a planar graph:
def enumerate_faces(g: nx.Graph):
    # Get a combinatorial embedding:
    is_planar, emb = nx.check_planarity(g)
    assert is_planar
    emb: nx.PlanarEmbedding = emb

    # Find a covering set of faces:
    faces = []
    rem = set(g.edges)
    while len(rem) > 0:
        # While there are untraversed edges, find the containing face:
        v, w = next(iter(rem))
        face = emb.traverse_face(v, w)
        faces.append(face)
        for i in range(len(face)):
            # Normalize and mark as traversed the edges in the face
            v, w = face[i], face[(i + 1) % len(face)]
            v, w = min(v, w), max(v, w)
            if (v, w) in rem: rem.remove((v, w))
    
    return faces

# Given a quad graph for a link, label the components of the link on the nodes
def label_components(g: nx.Graph):
    remaining = set(g.nodes)
    component = 0
    while len(remaining) > 0:
        # While there are untraversed nodes:
        node = next(iter(remaining))
        while True:
            # Follow this strand, moving diagonally across the crossing:
            remaining.remove(node)
            g.nodes[node]['component'] = component
            i, j = node // 4, node % 4
            opposite = 4*i + ((j + 2) % 4)
            remaining.remove(opposite)
            g.nodes[opposite]['component'] = component
            # Then follow the outbound edge to the next crossing:
            after = next(n for n in g.neighbors(opposite) if (n // 4) != i)
            # If we made it back to the start, we're done with this component:
            if after not in remaining: break
            node = after
        component += 1

# A learnable planar spring embedding a la Hopcroft and Kahn.
# The vertices of the outer face are mapped onto the unit circle at learnable angles,
# the interior vertices are solved for via Tutte's theorem
class LearnableEmbedding(torch.nn.Module):
    def __init__(self, g: nx.Graph, outer_face: list[int]):
        super().__init__()

        self.g = g
        self.outer_face = outer_face
        self.register_buffer('outer_indices', torch.tensor(self.outer_face, dtype=int))
        # The (unnormalized) gaps between outer face vertices along the unit circle
        self.outer_thetas = torch.nn.Parameter(torch.ones(len(self.outer_face), requires_grad=True))

        # Mask for the adjacency structure:
        self.register_buffer('mask', torch.zeros((g.number_of_nodes(), g.number_of_nodes())))
        self.register_buffer('diag_mask', torch.zeros(g.number_of_nodes()))
        for n in g.nodes:
            if n in self.outer_face:
                self.diag_mask[n] = 1.0
                continue

            for m in g.nodes:
                if g.has_edge(n, m):
                    self.mask[n, m] = 1.0
        # Learnable per-edge spring constants:
        self.weights = torch.nn.Parameter(torch.ones((g.number_of_nodes(), g.number_of_nodes()), requires_grad=True))

    # Compute the coordinates of the outer face
    def outer_points(self) -> torch.Tensor:
        # Normalize and compute absolute angles of the outer face vertices:
        thetas = torch.abs(self.outer_thetas)
        thetas = 2*np.pi * (thetas / torch.sum(thetas))
        thetas = torch.cumsum(thetas, dim=0) - thetas[0]
        # Map onto the unit circle:
        outer_points = torch.stack([
            torch.cos(thetas),
            torch.sin(thetas)
        ], dim=-1)
        return outer_points

    # Compute a planar embedding of the graph:
    def embed(self) -> torch.Tensor:
        # We use a weighted spring embedding following Hopcroft and Kahn (10.1007/BF01758769).
        # The interior vertices are defined by Ax = b, where b fixes the outer face points:
        outer_points = self.outer_points()
        b = torch.zeros((self.g.number_of_nodes(), 2), device=outer_points.device, dtype=outer_points.dtype)
        b[:, 0].scatter_(0, self.outer_indices, outer_points[:, 0])
        b[:, 1].scatter_(0, self.outer_indices, outer_points[:, 1])
        # And A is constructed from a weighted graph Laplacian. We remap the learned weights to be positive and symmetric.
        A = torch.abs(self.weights)
        A = (A + A.T) * self.mask
        A = A - torch.diag(torch.sum(A, axis=1)) + torch.diag(self.diag_mask)
        return torch.linalg.solve(A, b)

    # Find the centroid of each quad face along with the radius of the largest circle that can be inscribed there.
    def radii(self, emb: torch.Tensor = None) -> torch.Tensor:
        # First get the centroids as the mean of the embeddings in each face:
        if emb is None: emb = self.embed()
        emb = emb.reshape(-1, 4, 2)
        embp1 = torch.roll(emb, 1, 1)
        centroids = emb.mean(dim=1)

        # Calculate point-line distances from the centroid to each edge of the quad:
        x0, x1, x2 = centroids[:, None, 0], emb[:, :, 0], embp1[:, :, 0]
        y0, y1, y2 = centroids[:, None, 1], emb[:, :, 1], embp1[:, :, 1]
        numer = (y2 - y1)*x0 - (x2 - x1)*y0 + x2*y1 - y2*x1
        denom = torch.hypot(y2 - y1, x2 - x1)

        # The maximum radius is the minimum distance to the edges:
        radii = torch.amin(torch.abs(numer) / denom, dim=1)
        
        return torch.cat((centroids, radii[:, None]), dim=-1)
    
    # Find the minimum side length of each quad face
    def min_side(self, emb: torch.Tensor) -> torch.Tensor:
        emb = emb.reshape(-1, 4, 2)
        embp1 = torch.roll(emb, 1, 1)
        sides = torch.hypot(emb[:, :, 0] - embp1[:, :, 0], emb[:, :, 1] - embp1[:, :, 1])
        return torch.amin(sides, dim=1)

    # The loss function is the minimum 'feature size' of the current embedding.
    # i.e it is the minimum of side lengths and inscribed radii over all quad faces.
    # This should be maximized, so we return the negation.
    def loss(self) -> torch.Tensor:
        emb = self.embed()
        return -torch.min(torch.minimum(self.radii(emb)[:, 2], self.min_side(emb)))

@dataclasses.dataclass
class EmbeddedLink:
    """
    A planar embedding of a Link
    
    Attributes:
        g (nx.Graph): The corresponding quad graph 
        outer_face (list[int]): The node indices of the outer face vertices
        pos (np.ndarray): The positions of each node
        radii (np.ndarray): The center and radius of the inscribed circle in each quad
    """

    g: nx.Graph
    outer_face: list[int]
    pos: np.ndarray
    radii: np.ndarray

def find_embedding(
    pd_code: list[tuple[int, int, int, int]],
    iters: int = 1000, lr: float = 0.1, gamma: float = 0.4, progbar: bool = True,
    dtype: torch.dtype = torch.float32, device: torch.device = None
) -> EmbeddedLink:
    """
    Find a planar embedding of a link given by a planar diagram code.

    Parameters:
        iters (int): The number of gradient descent steps. Small links (< 10 crossings) can get away with ~200, 
            medium links (< 100 crossings) may require 1000-2000, large links (> 100 crossings) benefit from >= 5000.
        lr (float): The initial learning rate for optimization. Can be decreased for large links for improved stability.
        gamma (float): The annealing factor. The learning rate is multipled by this factor four times in stages.
        progbar (bool): Whether to display a progress bar (requires tqdm).
        dtype (torch.dtype): The dtype of the torch tensors. If the loss stays at zero, try switching to float64.
        device (torch.device): The torch device to use. e.g specify 'cuda' for nvidia GPUs.
    """

    g = pd_to_quad(pd_code)
    label_components(g)
    # Pick a large-ish outer face by finding the largest facial cycle in 
    # whatever combinatorial embedding networkx generates.
    outer_face = max(enumerate_faces(g), key=len)

    mod = LearnableEmbedding(g, outer_face).to(dtype)
    if device is not None:
        mod = mod.to(device=device)
    
    best_loss = 0.0
    best = mod.embed().clone().detach().cpu().numpy()
    best_radii = mod.radii().clone().detach().cpu().numpy()

    opt = torch.optim.Adam(mod.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, iters // 4, gamma=gamma)
    if progbar:
        import tqdm
        pbar = tqdm.trange(iters, leave=False)
    else:
        pbar = range(iters)

    for _ in pbar:
        opt.zero_grad()
        loss = mod.loss()
        loss.backward()
        opt.step()
        sched.step()

        if loss.detach().cpu().numpy() < best_loss:
            best_loss = loss.detach().clone().cpu().numpy()
            best = mod.embed().clone().detach().cpu().numpy()
            best_radii = mod.radii().clone().detach().cpu().numpy()
        
        if progbar:
            pbar.set_description(f'best={best_loss:.05f}, loss={loss.detach().cpu().numpy():.05f}, lr={sched.get_last_lr()[0]:.05f}')

    return EmbeddedLink(g, outer_face, best, best_radii)


### Rendering Embeddings:

# Given a quad face and a corner, find the quadrant exclusive to that corner
def corner_box(points: np.ndarray, i: int):
    a = points[i]
    b = (points[i] + points[(i + 1) % 4]) / 2.0
    c = points.mean(axis=0)
    d = (points[i] + points[(i + 3) % 4]) / 2.0
    return np.stack([a, b, c, d], axis=0)

def normalize(v):
    return v / np.linalg.norm(v)

# Compute a tangent vector for one strand entering the crossing inside a quad face:
def desired_center_tangent(points: np.ndarray, i: int):
    centroid = points.mean(axis=0)

    # Find the desired tangent as the average of the directions
    # to each opposite corner from the centroid
    a = normalize(centroid - points[i])
    b = normalize(points[(i + 2) % 4] - centroid)
    ab = normalize(a + b)

    # Do the same for the other strand in the crossing
    c = normalize(points[(i + 1) % 4] - centroid)
    d = normalize(centroid - points[(i + 3) % 4])
    cd = normalize(c + d)

    # If these are not too close together, we are good to go:
    if abs(np.dot(ab, cd)) < np.cos(np.pi / 4.0):
        return ab
    else:
        # Otherwise, scootch them away from each other a bit:
        if np.dot(ab, cd) < 0.0:
            new = normalize(ab + 0.5 * cd)
        else:
            new = normalize(ab - 0.5 * cd)
        return new

def unit_circle_tangent(x, y):
    return np.array([-y / np.sqrt(x**2 + y**2), x / np.sqrt(x**2 + y**2)])

# Given a tangent vector at a corner, force it to point inside the quad face:
def clip_tangent(points: np.ndarray, tangent: np.ndarray, i: int):
    ba = points[(i + 1) % 4] - points[i]
    bc = points[(i + 3) % 4] - points[i]
    
    # Use the cross product to find which vectors are on which side of the others:
    cross_t_ba = ba[0]*tangent[1]-ba[1]*tangent[0]
    cross_t_bc = bc[0]*tangent[1]-bc[1]*tangent[0]
    cross_ba_bc = bc[0]*ba[1]-bc[1]*ba[0]
    
    if cross_t_ba * cross_ba_bc > 0.0:
        # Too far clockwise, clip to ba
        return normalize(ba)
    elif cross_t_bc * cross_ba_bc < 0.0:
        # Too far counterclockwise, clip to bc
        return normalize(bc)
    else:
        return tangent

# Pick a tangent vector for a particular corner of a quad:
def desired_corner_tangent(g: nx.Graph, emb: np.ndarray, outer_face: list[int], i: int):
    if i in outer_face:
        # If we're on the outer face, we want to be tangent to the unit circle.
        tangent = unit_circle_tangent(emb[i,0], emb[i,1])
        # Find the next vertex along the outer face to make sure the tangent
        # is pointing along the quad and not away from it
        j = next(j for j in outer_face if (j // 4) == (i // 4) and i != j)
        to_next = emb[j] - emb[i]
        if np.dot(to_next, tangent) <= 0.0:
            tangent = -tangent
        return tangent
    
    # If we're not on the outer face, use the direction of the unique non-crossing
    # edge connected to this corner as the tangent, clipped to make sure it is within the quad
    j = next((j for j in g.neighbors(i) if j // 4 != i // 4))
    return clip_tangent(emb[4*(i//4):4*(i//4)+4], normalize(emb[i] - emb[j]), i % 4)

# Find the intersection of a ray with a line:
def ray_line_int(o, d, p1, p2):
    A = np.stack((d, p1 - p2), axis=1)
    b = p1 - o
    return np.linalg.solve(A, b)[0]

# Find the maximum distance you can go along the tangent vector from a corner 
# before you hit the bounds of its exclusive quadrant
def max_t_clip(points, tangent, i):
    # Intersect the tangent ray with the two opposite lines:
    t1 = ray_line_int(points[i], tangent, points[(i + 1) % 4], points[(i + 2) % 4])
    t2 = ray_line_int(points[i], tangent, points[(i + 3) % 4], points[(i + 2) % 4])
    # If t is negative, they do not intersect within the quad:
    t1 = t1 if t1 >= 0.0 else np.inf
    t2 = t2 if t2 >= 0.0 else np.inf
    return min(t1, t2)

# Render the graph embedding for a link along with its construction lines, for debugging purposes
def debug_render(link: EmbeddedLink, graph = True, circles = True, quadrants = True, tangents = True, controls = True):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10,10))

    # Draw the graph:
    if graph:
        pos = { n: link.pos[n] for n in link.g.nodes }
        nx.draw(link.g, pos=pos, node_size=1.0, edge_color=['C1' if link.g[u][v]['label'] == 'X' else 'k' for u, v in link.g.edges])

    # Draw the inscribed circles:
    if circles:
        tt = np.linspace(0, 2*np.pi, 100)
        for i in range(link.pos.shape[0]//4):
            pass
            plt.plot(link.radii[i,0] + link.radii[i,2]*np.cos(tt), link.radii[i,1] + link.radii[i,2]*np.sin(tt), '-C0')
        plt.plot(link.radii[:, 0], link.radii[:, 1], 'xC0')

    for i in range(link.pos.shape[0]//4):
        for j in range(4):
            box = corner_box(link.pos[4*i:4*i+4], j)
            a, b, c, d = box
            # Draw the exclusive quadrants:
            if quadrants:
                plt.plot([a[0],b[0],c[0],d[0],a[0]], [a[1],b[1],c[1],d[1],a[1]], ':C2')

            # Draw tangent lines:
            center_tangent = desired_center_tangent(link.pos[4*i:4*i+4], j)
            corner_tangent = desired_corner_tangent(link.g, link.pos, link.outer_face, 4*i+j)
            if tangents:
                plt.arrow(c[0], c[1], 0.05*center_tangent[0], 0.05*center_tangent[1], width=0.005, color='C2')
                plt.arrow(a[0], a[1], 0.05*corner_tangent[0], 0.05*corner_tangent[1], width=0.005, color='C2')

            # Draw control points:
            if controls:
                desired_t = np.linalg.norm(a - c) / 3.0
                max_t_corner = max_t_clip(box, corner_tangent, 0)
                max_t_center = max_t_clip(box, -center_tangent, 2)
                t_corner = min(desired_t, max_t_corner)
                t_center = min(desired_t, max_t_center)
                cp1 = a + t_corner * corner_tangent
                cp2 = c - t_center * center_tangent
                plt.plot([a[0], cp1[0], cp2[0], c[0]], [a[1], cp1[1], cp2[1], c[1]], '-C3')

def render_to_patches(link: EmbeddedLink, colors: list | str = None, **patch_kwargs) -> list:
    """
    Render the embedded link to a list of matplotlib patches.

    Parameters:
        link (EmbeddedLink): The link to render.
        colors (list | str): A list of colors to use for different components of the link. 
            If a single string is given, use all the same color. If None is given, pick colors automatically.
        patch_kwargs: Other arguments to pass to matplotlib.patches.PathPatch (e.g lw for line width).
    """

    import matplotlib.patches as mpatch
    import matplotlib.path as mpath

    # Track the vertices and path commands for each component:
    num_comps = max(comp for _, comp in link.g.nodes.data('component')) + 1
    verts = [[] for _ in range(num_comps)]
    codes = [[] for _ in range(num_comps)]

    # Render the non-quad edges of the outer face as circular arcs:
    for i in range(len(link.outer_face)):
        a, b = [link.outer_face[(i + k) % len(link.outer_face)] for k in range(2)]
        comp = link.g.nodes[a]['component']
        if link.g[a][b]['label'] == 'X': continue

        # Cubic Bezier approximation of unit circle:
        txa, tya = unit_circle_tangent(link.pos[a,0], link.pos[a,1])
        txb, tyb = unit_circle_tangent(link.pos[b,0], link.pos[b,1])
        theta = 2.0 * np.asin(np.sqrt((link.pos[a,0]-link.pos[b,0])**2+(link.pos[a,1]-link.pos[b,1])**2) / 2.0)
        l = (4.0 / 3.0) * np.tan(theta / 4.0)
        x1, y1 = link.pos[a,0] + l * txa, link.pos[a,1] + l * tya
        x2, y2 = link.pos[b,0] - l * txb, link.pos[b,1] - l * tyb

        verts[comp].extend([
            [link.pos[a,0], link.pos[a,1]],
            [x1, y1],
            [x2, y2],
            [link.pos[b,0], link.pos[b,1]]
        ])
        codes[comp].extend([
            mpath.Path.MOVETO,
            mpath.Path.CURVE4,
            mpath.Path.CURVE4,
            mpath.Path.CURVE4
        ])

    # Render every other non-quad edge as a straight line:
    for u, v, l in link.g.edges.data('label'):
        comp = link.g.nodes[u]['component']
        if l == 'X' or u in link.outer_face: continue
        verts[comp].extend([
            [link.pos[u,0], link.pos[u,1]],
            [link.pos[v,0], link.pos[v,1]]
        ])
        codes[comp].extend([
            mpath.Path.MOVETO,
            mpath.Path.LINETO
        ])

    # Now we render each crossing, considering each segment from a corner of the quad to the centroid separately
    for i in range(link.pos.shape[0]//4):
        for j in range(4):
            comp = link.g.nodes[4*i+j]['component']

            # Find the exclusive quadrant for this corner:
            box = corner_box(link.pos[4*i:4*i+4], j)
            a, b, c, d = box
            
            # Find good tangents for the segment at the corner and at the centroid:
            center_tangent = desired_center_tangent(link.pos[4*i:4*i+4], j)
            corner_tangent = desired_corner_tangent(link.g, link.pos, link.outer_face, 4*i+j)
            
            # We would like to space control points evenly along the segment
            # but this may not be possible if it would be outside the exclusive quadrant,
            # so we clip it to make sure that it is always inside. Because of the convex
            # hull property of bezier curves, this ensures that the segments for each 
            # corner never intersect.
            desired_t = np.linalg.norm(a - c) / 3.0
            max_t_corner = max_t_clip(box, corner_tangent, 0)
            max_t_center = max_t_clip(box, -center_tangent, 2)
            t_corner = min(desired_t, max_t_corner)
            t_center = min(desired_t, max_t_center)
            cp1 = a + t_corner * corner_tangent
            cp2 = c - t_center * center_tangent
            
            if j % 2 == 0:
                # If this is an undercrossing strand, we want to back off from the centroid
                # in order to make a gap that indicates it is crossing under.

                # Compute the position of the control point for the segment on the opposite side of the crossing:
                box_opposite = corner_box(link.pos[4*i:4*i+4], (j + 2) % 4)
                desired_t_opposite = np.linalg.norm(box_opposite[0] - box_opposite[2]) / 3.0
                t_center_opposite = min(max_t_clip(box_opposite, center_tangent, 2), desired_t_opposite)

                # By default, we make the gap equal to 1/4 of the distance to the nearest control point
                # but clamp this from below to ensure legibility. We then clamp again from above to make
                # sure the endpoint is always after the control point, and hence inside the exclusive quadrant
                gap = min(0.95 * min(t_center, t_center_opposite), max(0.25 * min(t_center, t_center_opposite), 0.02))
                end = c - gap * center_tangent
            else:
                end = c

            verts[comp].extend([
                [a[0], a[1]],
                [cp1[0], cp1[1]],
                [cp2[0], cp2[1]],
                [end[0], end[1]]
            ])
            codes[comp].extend([
                mpath.Path.MOVETO,
                mpath.Path.CURVE4,
                mpath.Path.CURVE4,
                mpath.Path.CURVE4
            ])

    # Sort by largest component first so that this becomes black in the default color scheme.
    verts.sort(key=len, reverse=True)
    codes.sort(key=len, reverse=True)

    patches = []
    for comp in range(num_comps):
        path = mpath.Path(verts[comp], codes[comp])

        if isinstance(colors, str):
            edgecolor = colors
        elif isinstance(colors, list):
            edgecolor = colors[comp]
        elif colors is None:
            edgecolor = 'k' if comp == 0 else f'C{comp - 1}'

        patches.append(mpatch.PathPatch(path, facecolor='none', edgecolor=edgecolor, **patch_kwargs))

    return patches

def render_to_figure(
    link: EmbeddedLink, colors: list | str = None,
    fig_kwargs: dict = None, axes_kwargs: dict = None, **patch_kwargs
):
    """
    Render the embedded link to a matplotlib figure.

    Parameters:
        link (EmbeddedLink): The link to render.
        colors (list | str): A list of colors to use for different components of the link. 
            If a single string is given, use all the same color. If None is given, pick colors automatically.
        fig_kwargs: Other arguments to pass to matplotlib.pyplot.figure (e.g figsize).
        axes_kwargs: Other arguments to pass to matplotlib.pyplot.axes (e.g aspect, xlim).
        patch_kwargs: Other arguments to pass to matplotlib.patches.PathPatch (e.g lw for line width).
    """
    import matplotlib.pyplot as plt

    patches = render_to_patches(link, colors, **patch_kwargs)

    if fig_kwargs is None:
        fig_kwargs = {}
    if 'figsize' not in fig_kwargs:
        fig_kwargs['figsize'] = (10, 10)
    if 'facecolor' not in fig_kwargs:
        fig_kwargs['facecolor'] = 'none'

    if axes_kwargs is None:
        axes_kwargs = {}
    if 'aspect' not in axes_kwargs:
        axes_kwargs['aspect'] = 'equal'
    if 'xlim' not in axes_kwargs:
        axes_kwargs['xlim'] = (-1.2, 1.2)
    if 'ylim' not in axes_kwargs:
        axes_kwargs['ylim'] = (-1.2, 1.2)

    fig = plt.figure(**fig_kwargs)
    ax = plt.axes(**axes_kwargs)
    ax.set_axis_off()

    for patch in patches:
        ax.add_patch(patch)

    return fig

def render_to_image(
    link: EmbeddedLink, colors: list | str = None, format: str = 'svg',
    fig_kwargs: dict = None, axes_kwargs: dict = None, **patch_kwargs
):
    """
    Render the embedded link to an image string using matplotlib. Does not save to a file, returns the image data directly.

    Parameters:
        link (EmbeddedLink): The link to render.
        colors (list | str): A list of colors to use for different components of the link. 
            If a single string is given, use all the same color. If None is given, pick colors automatically.
        format (str): The format 
        fig_kwargs: Other arguments to pass to matplotlib.pyplot.figure (e.g figsize).
        axes_kwargs: Other arguments to pass to matplotlib.pyplot.axes (e.g aspect, xlim).
        patch_kwargs: Other arguments to pass to matplotlib.patches.PathPatch (e.g lw for line width).
    """
    import matplotlib.pyplot as plt

    fig = render_to_figure(link, colors, fig_kwargs, axes_kwargs, **patch_kwargs)
    buf = io.BytesIO()
    fig.savefig(buf, format=format, bbox_inches='tight')
    plt.close(fig)

    if format == 'svg':
        return buf.getvalue().decode()
    else:
        return buf.getvalue()

__all__ = ["render_to_image", "render_to_figure", "render_to_patches", "EmbeddedLink", "find_embedding"]

if __name__ == "__main__":
    iters, lr, gamma = int(args.iters), float(args.rate), float(args.anneal)
    link = find_embedding(
        pd, iters, lr, gamma, progbar=not args.quiet, 
        dtype=torch.float64 if args.double else torch.float32, device=args.gpu
    )

    if args.colors is not None:
        if ',' in args.colors:
            colors = [c.strip() for c in args.colors.split(',')]
        else:
            colors = args.colors
    else:
        colors = None
    output = render_to_image(link, colors, format, fig_kwargs={ 'facecolor': args.background }, lw=float(args.line_width))
    
    if args.output is None:
        if format == "svg":
            sys.stdout.write(output)
            sys.stdout.flush()
        else:
            sys.stdout.buffer.write(output)
            sys.stdout.buffer.flush()
    else:
        if format == "svg":
            open(args.output, "w").write(output)
        else:
            open(args.output, "wb").write(output)
