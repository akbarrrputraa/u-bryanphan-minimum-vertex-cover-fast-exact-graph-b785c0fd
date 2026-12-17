import os


def greedy_alpha(adj, mask):
    """Cheap lower bound on alpha(mask): degree-order greedy pass."""
    verts = []
    mm = mask
    while mm:
        lsb = mm & -mm
        v = lsb.bit_length() - 1
        verts.append(((adj[v] & mask).bit_count(), v))
        mm ^= lsb
    verts.sort()
    sel = 0
    cnt = 0
    for _, v in verts:
        if not adj[v] & sel:
            sel |= 1 << v
            cnt += 1
    return cnt


def alpha_sparse(adj, mask):
    """Exact alpha by branch and bound on the original graph."""
    best = greedy_alpha(adj, mask)
    seen = {}

    def rec(mask, cur):
        nonlocal best
        if seen.get(mask, -1) >= cur:
            return
        seen[mask] = cur
        while True:
            if not mask:
                if cur > best:
                    best = cur
                return
            pop = mask.bit_count()
            if cur + pop <= best:
                return
            # Scan degrees once: max vertex, min vertex.
            maxv = -1
            maxd = -1
            minv = -1
            mind = 99
            mm = mask
            while mm:
                lsb = mm & -mm
                v = lsb.bit_length() - 1
                d = (adj[v] & mask).bit_count()
                if d > maxd:
                    maxd = d
                    maxv = v
                if d < mind:
                    mind = d
                    minv = v
                mm ^= lsb
            if mind == 0:
                cur += 1
                mask ^= 1 << minv
                continue
            if mind == 1:
                nb = adj[minv] & mask
                cur += 1
                mask &= ~((1 << minv) | nb)
                continue
            if seen.get(mask, -1) > cur:
                return
            seen[mask] = cur
            if mind == 2:
                nb = adj[minv] & mask
                lsb = nb & -nb
                a = lsb.bit_length() - 1
                b = (nb ^ lsb).bit_length() - 1
                if (adj[a] >> b) & 1:
                    # Triangle at minv: some optimum contains minv.
                    cur += 1
                    mask &= ~((1 << minv) | nb)
                    continue
                # Some optimum contains minv, or both its neighbours.
                rec(mask & ~((1 << minv) | (1 << a) | (1 << b)
                             | adj[a] | adj[b]), cur + 2)
                rec(mask & ~((1 << minv) | nb), cur + 1)
                return
            # Branch on a maximum-degree vertex: exclude it, or take it.
            rec(mask ^ (1 << maxv), cur)
            rec(mask & ~(adj[maxv] | (1 << maxv)), cur + 1)
            return

    rec(mask, 0)
    return best


def alpha_dense(adj, mask):
    """Exact alpha as a maximum clique of the complement (Tomita MCQ)."""
    # Relabel so low indices are high-degree in the complement; the colour
    # sort then picks them first inside each colour class.
    verts = []
    mm = mask
    while mm:
        lsb = mm & -mm
        v = lsb.bit_length() - 1
        verts.append(((adj[v] & mask).bit_count(), v))
        mm ^= lsb
    verts.sort()
    # Degree-order greedy independent set as the starting lower bound.
    sel = 0
    best = 0
    for _, v in verts:
        if not adj[v] & sel:
            sel |= 1 << v
            best += 1
    n = len(verts)
    index = {v: i for i, (_, v) in enumerate(verts)}
    full = (1 << n) - 1
    cadj = [0] * n
    for i, (_, v) in enumerate(verts):
        cm = 0
        nb = mask & ~adj[v] & ~(1 << v)
        while nb:
            lsb = nb & -nb
            cm |= 1 << index[lsb.bit_length() - 1]
            nb ^= lsb
        cadj[i] = cm
    mask = full

    def color_sort(p):
        # Greedy colouring of the complement by bitmask colour classes:
        # same-colour vertices are pairwise non-adjacent there, so a clique
        # takes at most one vertex of each colour.
        order = []
        colors = []
        color = 0
        while p:
            color += 1
            q = p
            while q:
                lsb = q & -q
                v = lsb.bit_length() - 1
                order.append(v)
                colors.append(color)
                p ^= lsb
                q &= ~lsb & ~cadj[v]
        return order, colors

    def expand(cands, colors, depth):
        nonlocal best
        # prefix[i] = mask of cands[:i]
        prefix = [0] * (len(cands) + 1)
        acc = 0
        for i, v in enumerate(cands):
            prefix[i] = acc
            acc |= 1 << v
        prefix[len(cands)] = acc
        for i in range(len(cands) - 1, -1, -1):
            if depth + colors[i] <= best:
                return
            v = cands[i]
            new = prefix[i] & cadj[v]
            if new:
                order, col = color_sort(new)
                expand(order, col, depth + 1)
            elif depth + 1 > best:
                best = depth + 1

    order, colors = color_sort(mask)
    if colors and colors[-1] > best:
        expand(order, colors, 0)
    return best


def matching_size(adj, left, right):
    """Maximum bipartite matching; left/right are vertex masks."""
    match_r = {}
    matched_right = 0
    unmatched = []
    mm = left
    while mm:
        lsb = mm & -mm
        v = lsb.bit_length() - 1
        avail = adj[v] & right & ~matched_right
        if avail:
            u = (avail & -avail).bit_length() - 1
            match_r[u] = v
            matched_right |= 1 << u
        else:
            unmatched.append(v)
        mm ^= lsb
    size = len(match_r)

    def try_augment(v, seen):
        mm = adj[v] & right & ~seen
        while mm:
            lsb = mm & -mm
            u = lsb.bit_length() - 1
            seen |= lsb
            w = match_r.get(u, -1)
            if w < 0 or try_augment(w, seen):
                match_r[u] = v
                return True
            mm ^= lsb
        return False

    for v in unmatched:
        if try_augment(v, 0):
            size += 1
    return size


def cover_size(adj, n):
    remaining = 0
    for v in range(n):
        if adj[v]:
            remaining |= 1 << v
    total = 0
    while remaining:
        # One connected component, 2-coloured on the way out.
        lsb = remaining & -remaining
        comp = lsb
        color0 = lsb
        color1 = 0
        frontier = lsb
        parity = 0
        bipartite = True
        remaining ^= lsb
        while frontier:
            neigh = 0
            mm = frontier
            while mm:
                l2 = mm & -mm
                neigh |= adj[l2.bit_length() - 1]
                mm ^= l2
            if neigh & (color0 if parity == 0 else color1):
                bipartite = False
            new = neigh & remaining
            if new:
                comp |= new
                remaining &= ~new
                if parity == 0:
                    color1 |= new
                else:
                    color0 |= new
            frontier = new
            parity ^= 1
        cn = comp.bit_count()
        if cn <= 2:
            total += cn - 1
        elif bipartite:
            if color0.bit_count() <= color1.bit_count():
                total += matching_size(adj, color0, color1)
            else:
                total += matching_size(adj, color1, color0)
        else:
            degsum = 0
            mm = comp
            while mm:
                l2 = mm & -mm
                degsum += (adj[l2.bit_length() - 1] & comp).bit_count()
                mm ^= l2
            if degsum >= 6 * cn:
                total += cn - alpha_dense(adj, comp)
            else:
                total += cn - alpha_sparse(adj, comp)
    return total


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = list(map(int, fh.read().split()))
    out = []
    pos = 1
    for _ in range(data[0]):
        n = data[pos]
        m = data[pos + 1]
        pos += 2
        adj = [0] * n
        end = pos + 2 * m
        while pos < end:
            u = data[pos]
            v = data[pos + 1]
            adj[u] |= 1 << v
            adj[v] |= 1 << u
            pos += 2
        out.append(str(cover_size(adj, n)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
