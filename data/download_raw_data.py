import argparse

import datatools.download.bepro as bepro
import datatools.download.statsbomb as statsbomb
import datatools.download.wyscout as wyscout

def run_provider(provider: str):
    if provider == "bepro":
        bepro.load_bepro_data()
    elif provider == "statsbomb":
        statsbomb.load_statsbomb_data()
    elif provider == "wyscout":
        wyscout.load_wyscout_data()
    else:
        raise ValueError(f"Unknown provider: {provider}")

if __name__ == "__main__":
    """
        python data/download_raw_data.py --provider bepro 
        python data/download_raw_data.py --provider statsbomb 
        python data/download_raw_data.py --provider wyscout
        python data/download_raw_data.py --all
    """
    parser = argparse.ArgumentParser(
        description="Fetch raw football data from multiple providers"
    )

    parser.add_argument(
        "--provider",
        type=str,
        choices=["bepro", "statsbomb", "wyscout"],
        help="Data provider to fetch from"
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Fetch raw data from all providers"
    )

    args = parser.parse_args()

    if not args.all and args.provider is None:
        parser.error("Either --provider or --all must be specified.")
        
    if args.all:
        for provider in ["bepro", "statsbomb", "wyscout"]:
            run_provider(provider)
    else:
        run_provider(args.provider)