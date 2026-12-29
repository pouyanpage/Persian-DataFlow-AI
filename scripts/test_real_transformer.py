
import pandas as pd

from persian_dataflow.operators.transformers import TransformerTextClassifier


class MemoryStorage:
    def __init__(self, dataframe):
        self.dataframe = dataframe
        self.output = None

    def read(self, output_type):
        if output_type != "dataframe":
            raise ValueError(f"Unsupported output type: {output_type}")
        return self.dataframe

    def write(self, data):
        self.output = data


def main():
    model_name =  "HooshvareLab/bert-fa-base-uncased-sentiment-snappfood"
    dataframe = pd.DataFrame({
        "text": [
        "غذا بسیار خوشمزه بود و کیفیت عالی داشت.",
        "از خرید خودم کاملاً راضی هستم.",
        "غذا سرد و بی‌کیفیت بود و اصلاً دوست نداشتم.",
        "کیفیت بسیار بد بود و از خریدم پشیمان شدم.",
    ]
    })

    storage = MemoryStorage(dataframe)

    classifier = TransformerTextClassifier(
        model_name=model_name,
        text_column="text",
        prediction_column="sentiment",
        probability_column="probabilities",
        batch_size=2,
        max_length=128,
        device="cpu",
        local_files_only=False,
    )

    print("Loading model and running inference...")
    classifier.run(storage)

    if storage.output is None:
        raise RuntimeError("Classifier did not produce output.")

    print("\nDevice:", classifier.model_manager.device)
    print("\nResults:")
    print(storage.output.to_string(index=False))

    print("\nTest passed: real Hugging Face inference completed.")


if __name__ == "__main__":
    main()
