from absig.clinical_relevance import main as cr_main
from absig.generate_data import main as generate_data_main
from absig.heatmaps import main as heatmaps_main
from absig.peptides import main as peptides_main
from absig.roc_overlap import main as roc_main


def main():
    print("Generating synthetic data...")
    generate_data_main()

    print("\nRunning clinical relevance analysis...")
    cr_main()

    print("\nRunning heatmaps analysis...")
    heatmaps_main()

    print("\nRunning ROC analysis...")
    roc_main()

    print("\nRunning peptides analysis...")
    peptides_main()


if __name__ == "__main__":
    main()
