from config import TrainConfig
from data_utils import load_dp_pickle, validate_new_schema


def main():
    cfg = TrainConfig()
    path = cfg.resolve_data_path()
    data = load_dp_pickle(path)
    print("Using dataset:", path)

    for split_name in ("train", "test"):
        split = data[split_name]
        validate_new_schema(split, split_name)
        print(f"\n{split_name}")
        for key in ("returns", "X_path", "rho_path", "b_path", "c_path", "weights", "utility", "X0"):
            value = split.get(key)
            shape = getattr(value, "shape", None)
            print(f"{key}: {shape if shape is not None else 'missing'}")
        print("errors:", len(split.get("errors", [])))


if __name__ == "__main__":
    main()
