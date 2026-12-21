import os
import pickle
from src.train_local_pure import main as train_pure_ensemble, predict_proba_dual, MODEL_OUT


def test_inference(
    review_text: str,
    category: str = "Home_and_Kitchen_5",
    verified: str = "U",
    rating: str = "U",
    title: str = "",
):
    if not os.path.exists(MODEL_OUT):
        raise FileNotFoundError(
            f"Model not found at '{MODEL_OUT}'. Run training first."
        )

    with open(MODEL_OUT, "rb") as f:
        bundle = pickle.load(f)

    prob_fake = predict_proba_dual(
        bundle,
        text=review_text,
        category=category,
        verified=verified,
        rating=rating,
        title=title,
    )
    is_fake = prob_fake >= 0.5
    label = "FAKE / DECEPTIVE" if is_fake else "GENUINE / AUTHENTIC"
    confidence = prob_fake if is_fake else (1.0 - prob_fake)

    print("\n--- Live Test Review ---")
    print(f"Category     : {category}")
    print(f"Verified     : {verified} | Rating: {rating}")
    print(f"Input Review : {review_text}")
    print(f"Prediction   : {label} ({confidence * 100:.2f}% confidence)")
    print(f"Probabilities: Fake={prob_fake * 100:.2f}% | Genuine={(1.0 - prob_fake) * 100:.2f}%")


if __name__ == "__main__":
    print(">>> STEP 1: TRAINING & EVALUATING PURE-PYTHON TF-IDF ENSEMBLE...")
    train_pure_ensemble()

    print("\n>>> STEP 2: VERIFYING SAVED MODEL ARTIFACT...")
    if os.path.exists(MODEL_OUT):
        size_mb = os.path.getsize(MODEL_OUT) / (1024 * 1024)
        print(f"Artifact OK: {MODEL_OUT} ({size_mb:.2f} MB)")
    else:
        raise FileNotFoundError(f"Expected artifact missing: {MODEL_OUT}")

    print("\n>>> STEP 3: TESTING SAMPLE REVIEWS...")
    sample_review = "This item is super wonderful! Best purchase ever made in my life!! WOW"
    test_inference(sample_review, category="Home_and_Kitchen_5", verified="N", rating="5")

    genuine_sample = (
        "Bought this kettle in March. It boils fast and pours cleanly, "
        "though the lid button feels a bit stiff after six months of daily use."
    )
    test_inference(genuine_sample, category="Home_and_Kitchen_5", verified="Y", rating="4")