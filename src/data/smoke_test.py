from src.data.load_data import load_train
from src.data.preprocess import preprocess_train_for_target
from src.data.features import build_features

def main():
    df = load_train("data/raw/train.csv")
    df2 = preprocess_train_for_target(df, "FFV").head(200)
    X = build_features(df2)
    print("OK",
          "rows_in_train=", len(df),
          "rows_for_FFV=", len(df2),
          "X_shape=", X.shape)

if __name__ == "__main__":
    main()
