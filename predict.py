import argparse
from pathlib import Path
from detect.detecter import Predict

def parsing_args():
    parser = argparse.ArgumentParser(description="Training")
    parser.add_argument("-w", "--weights", type=Path, default=None, help="weights file")
    parser.add_argument("-m", "--model", type=str, default="tracknetv3")
    parser.add_argument("-sq", "--sq", type=int, default=3, help="sequence length")
    parser.add_argument("--source", type=Path, default=None, help="videos path")
    parser.add_argument("--imgsz", default=[288, 512], nargs=2, type=int, help="image size ex) --imgsz 288 512")
    parser.add_argument("-v", "--view", action="store_true", help="show images")
    parser.add_argument("-s", "--save", action="store_true", help="save result csv")
    args = parser.parse_args()
    return args

def main(args):
    Predict(args).run()

if __name__ == "__main__":
    args = parsing_args()
    main(args)