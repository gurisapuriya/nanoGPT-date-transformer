from tasks import make_splits, TASK_NAMES
from student_info import STUDENT_ID

TASK = 0

sp = make_splits(TASK)

train = sp["train"]
test_in = sp["test_in"]
test_long = sp["test_long"]

print("=" * 50)
print(f"Student ID: {STUDENT_ID}")
print(f"Task: {TASK_NAMES[TASK]}")
print("=" * 50)

print(f"Training samples: {len(train):,}")
print(f"Test In samples: {len(test_in):,}")
print(f"Test Long samples: {len(test_long):,}")
print(f"Length cutoff: {sp['cut']}")

def display_samples(dataset, name, n=5):
    print(f"\n--- {name} ---")

    for source, target in dataset[:n]:
        print(f"{source:<35} -> {target}")

display_samples(train, "Training Samples")
display_samples(test_in, "Test In Samples")
display_samples(test_long, "Test Long Samples")

def analyze_lengths(dataset, name):

    source_lengths = [
        len(source) for source, target in dataset
    ]

    target_lengths = [
        len(target) for source, target in dataset
    ]

    total_lengths = [
        len(source) + len(target) for source, target in dataset
    ]

    print(f"\n--- {name} Length Analysis ---")

    print(f"{'Type':<15} {'Min':<8} {'Max':<8} {'Average':<10}")
    print("-" * 42)

    for label, lengths in [
        ("Source", source_lengths),
        ("Target", target_lengths),
        ("Total", total_lengths)
    ]:

        minimum = min(lengths)
        maximum = max(lengths)
        average = sum(lengths) / len(lengths)

        print(f"{label:<15} {minimum:<8} {maximum:<8} {average:<10.2f}")

analyze_lengths(train, "Training")
analyze_lengths(test_in, "Test In")
analyze_lengths(test_long, "Test Long")