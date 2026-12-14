"""Seed list parsing shared by the evaluation command-line tools."""


def parse_seeds(text: str) -> list[int]:
    """Parse comma-separated integers and inclusive ranges, e.g. '600-602,610'."""
    result = []
    for part in str(text).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            low, high = part.split('-', 1)
            result.extend(range(int(low), int(high) + 1))
        else:
            result.append(int(part))
    return result
