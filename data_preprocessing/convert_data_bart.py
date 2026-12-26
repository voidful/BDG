if __package__:
    from .race_data import main
else:
    from race_data import main


if __name__ == "__main__":
    main(bart=True)
