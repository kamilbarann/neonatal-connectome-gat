"""Show how a synthetic structural connectome becomes an undirected graph."""


def main() -> None:
    regions = (
        ("Left thalamus", 0.24),
        ("Right thalamus", 0.26),
        ("Left precentral gyrus", 0.19),
        ("Right precentral gyrus", 0.20),
    )
    streamline_counts = (
        (0, 0, 125, 0),
        (0, 0, 0, 110),
        (125, 0, 0, 75),
        (0, 110, 75, 0),
    )

    # The upper triangle lists each undirected connection once.
    edges = [
        (source, target, count)
        for source, row in enumerate(streamline_counts)
        for target, count in enumerate(row[source + 1 :], start=source + 1)
        if count > 0
    ]

    print("Synthetic neonatal structural connectome")
    print(f"One example infant with {len(regions)} regions and {len(edges)} connections.")
    print(f"\n{'Node':>4}  {'Brain region':<25}  {'Mean FA':>7}")
    for node, (name, mean_fa) in enumerate(regions):
        print(f"{node:>4}  {name:<25}  {mean_fa:>7.2f}")

    print(f"\n{'Undirected edge':<17}  {'Streamline count':>16}")
    for source, target, count in edges:
        edge = f"{source} -- {target}"
        print(f"{edge:<17}  {count:>16}")

    print("\nThe full graph is one input to a preterm-versus-term classifier.")
    print("Regional mean fractional anisotropy (FA) is a node feature.")
    print("Streamline count is an edge weight.")


if __name__ == "__main__":
    main()
