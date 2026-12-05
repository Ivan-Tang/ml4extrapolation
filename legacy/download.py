import argparse

from dateutil.parser import parse

from nf2.data.download import download_SHARP_series
from nf2.data.download_range import main as download_range_main

def main():  # workaround for entry_points
    download_range_main()

if __name__ == '__main__':
    main()