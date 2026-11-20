import sys
import os
import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(os.path.abspath(".."))
from server import evaluate_question

# Senarai soalan untuk penilaian / Questions to evaluate
questions = [
    "Apakah simptom tuberkulosis pulmonari?",
    "Bagaimana tuberkulosis berjangkit?",
    "Berapa lama rawatan tuberkulosis?",
]

# Nilai k untuk diuji / Values of k to test
k_values = range(1, 6)

# DataFrame untuk merekod keputusan / DataFrame to record results
data = []

print("Memulakan penilaian pelbagai soalan...\n")

for question in questions:
    print(f"\nSoalan: {question}\n")

    ks = []
    masa_total = []
    masa_model = []
    token_prompt = []

    for k in k_values:
        print(f"k = {k}")
        result = evaluate_question(question, k=k)

        print(
            f"    Masa keseluruhan: {result['time_total']} s | "
            f"Model: {result['time_model']} s | "
            f"Token: {result['tokens']}"
        )

        data.append({
            "Soalan": question,
            "k": k,
            "Masa Keseluruhan (ms)": round(result['time_total'] * 1000, 2),
            "Masa Model (ms)": round(result['time_model'] * 1000, 2),
            "Token Prompt Dianggarkan": result['tokens'],
        })

        ks.append(k)
        masa_total.append(result['time_total'])
        masa_model.append(result['time_model'])
        token_prompt.append(result['tokens'])

    # Graf Masa Keseluruhan / Total Time Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(ks, [t * 1000 for t in masa_total], marker='o')
    ax1.set_title(f"Masa Keseluruhan (ms)\n{question[:50]}")
    ax1.set_xlabel("Bilangan Chunks (k)")
    ax1.set_ylabel("Masa (ms)")
    ax1.grid(True)

    ax2.plot(ks, token_prompt, marker='o', color='orange')
    ax2.set_title(f"Token Prompt Dianggarkan\n{question[:50]}")
    ax2.set_xlabel("Bilangan Chunks (k)")
    ax2.set_ylabel("Token")
    ax2.grid(True)

    plt.tight_layout()
    plt.show()

# Simpan keputusan dalam CSV / Save results to CSV
df_results = pd.DataFrame(data)
df_results.to_csv("evaluation.csv", index=False)
print("\nKeputusan disimpan dalam evaluation.csv")
