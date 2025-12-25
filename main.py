def main():
    n = int(input())
    results = []
    while n:
        X = int(input())
        # read exactly the next line of Ys, convert all to int
        ys = [int(num) for num in input().split()]

        # if the count doesn’t match, it’s an error
        if X != len(ys):
            results.append("-1")
            n -= 1
            continue

        # compute sum of fourth powers for non-positive
        total = sum(y**4 for y in ys if y <= 0)
        results.append(str(total))

        n -= 1
    # after reading all cases, print one result per line
    print("\n".join(results))


if __name__ == "__main__":
    main()