
import os
import json
import time
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

# STEP 1: Load environment variables
base_path = Path(__file__).parent

load_dotenv(base_path / ".env")

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

if not api_key:
    raise ValueError("Gemini API key not found in .env")

client = genai.Client(api_key=api_key)

print("Gemini API key loaded successfully")


# STEP 2: Load golden set
golden_file = base_path / "golden_set.json"

if not golden_file.exists():
    raise FileNotFoundError("golden_set.json not found")

with open(
    golden_file,
    "r",
    encoding="utf-8-sig"
) as file:
    golden_set = json.load(file)

if not golden_set:
    raise ValueError("Golden set is empty")

print("Total questions:", len(golden_set))


# STEP 3: Zero-shot prompting
def zero_shot(question):

    return f"""
    Answer the following question accurately
    in 1-3 sentences.

    Question: {question}
    """


# STEP 4: Few-shot prompting
def few_shot(question):

    return f"""
    Answer the following question accurately
    in 1-3 sentences.

    Example 1:
    Question: What is supervised learning?
    Answer: Supervised learning is a machine
    learning method that uses labelled data.

    Example 2:
    Question: What is overfitting?
    Answer: Overfitting occurs when a model
    performs well on training data but poorly
    on unseen data.

    Question: {question}
    Answer:
    """


# STEP 5: Role prompting
def role_prompt(question):

    return f"""
    You are an expert in Generative AI
    and Large Language Models.

    Answer the following question accurately
    in 1-3 sentences.

    Question: {question}
    """


# STEP 6: Generate Gemini response with retry
def generate_answer(prompt):

    for attempt in range(5):

        try:

            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0
                )
            )

            if not response.text:
                raise RuntimeError(
                    "Gemini returned no text"
                )

            return response.text.strip()

        except Exception as e:

            error_message = str(e).upper()

            temporary_error = (
                "503" in error_message
                or "UNAVAILABLE" in error_message
                or "429" in error_message
                or "RESOURCE_EXHAUSTED" in error_message
            )

            if temporary_error:

                if attempt == 4:
                    raise RuntimeError(
                        "Gemini is unavailable or quota "
                        "is exhausted after 5 attempts."
                    ) from e

                wait_time = 5 * (attempt + 1)

                print(
                    f"Temporary Gemini error. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

            else:
                raise


# STEP 7: Calculate keyword score
def keyword_score(answer, keywords):

    if not keywords:
        return 0

    answer = answer.lower()

    matched = sum(
        1 for keyword in keywords
        if keyword.lower() in answer
    )

    return (matched / len(keywords)) * 100


# STEP 8: Define prompting techniques
techniques = {

    "Zero-shot": zero_shot,

    "Few-shot": few_shot,

    "Role prompting": role_prompt

}


# STEP 9: Initialize results
results = []

detailed_results = []


# STEP 10: Evaluate all techniques
for name, prompt_function in techniques.items():

    scores = []

    print("\nEvaluating:", name)

    for item in golden_set:

        question = item["question"]

        expected = item["expected_answer"]

        keywords = item["keywords"]

        prompt = prompt_function(question)

        try:

            answer = generate_answer(prompt)

            score = keyword_score(
                answer,
                keywords
            )

            scores.append(score)

            detailed_results.append({

                "Technique": name,

                "Question ID": item["id"],

                "Question": question,

                "Expected Answer": expected,

                "Generated Answer": answer,

                "Keyword Score (%)": round(
                    score, 2
                )

            })

            print(
                item["id"],
                "Score:",
                round(score, 2)
            )

        except Exception as e:

            print(
                "Error for question",
                item["id"],
                ":",
                str(e)
            )

            raise

    average_score = sum(scores) / len(scores)

    results.append({

        "Technique": name,

        "Total Questions": len(golden_set),

        "Full Keyword Matches": sum(
            score == 100 for score in scores
        ),

        "Average Score (%)": round(
            average_score, 2
        )

    })


# STEP 11: Display comparison table
df = pd.DataFrame(results)

print("\n")
print("=" * 60)
print("       PERFORMANCE COMPARISON")
print("=" * 60)

print(df.to_string(index=False))


# STEP 12: Save summary CSV
df.to_csv(

    base_path / "prompt_comparison_summary.csv",

    index=False

)


# STEP 13: Save detailed CSV
pd.DataFrame(detailed_results).to_csv(

    base_path / "prompt_evaluation_results.csv",

    index=False

)


# STEP 14: Visualize performance
plt.figure(figsize=(9, 5))

bars = plt.bar(

    df["Technique"],

    df["Average Score (%)"]

)

plt.xlabel("Prompting Techniques")

plt.ylabel("Average Keyword Score (%)")

plt.title(
    "Gemini Prompting Techniques Comparison"
)

plt.ylim(0, 110)

for bar, score in zip(
    bars,
    df["Average Score (%)"]
):

    plt.text(

        bar.get_x() + bar.get_width() / 2,

        bar.get_height() + 2,

        f"{score:.2f}%",

        ha="center"

    )


plt.tight_layout()

plt.savefig(

    base_path / "prompt_comparison.png",

    dpi=300,

    bbox_inches="tight"

)

plt.show()


# STEP 15: Completion message
print("\n" + "=" * 60)

print("EVALUATION COMPLETED SUCCESSFULLY")

print("=" * 60)

print("\nGenerated files:")

print("1. prompt_comparison_summary.csv")

print("2. prompt_evaluation_results.csv")

print("3. prompt_comparison.png")
