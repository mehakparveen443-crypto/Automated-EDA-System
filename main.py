import pandas as pd
import matplotlib.pyplot as plt
import os

# Create output folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load 10,000 records dataset
df = pd.read_csv(r"C:\Users\user\student_data_10000.csv")

print("Dataset Loaded Successfully!")
print("Original Dataset Shape:", df.shape)


# Data Cleaning Function
def clean_data(data):
    data = data.copy()

    # Remove duplicate records
    data = data.drop_duplicates()

    # Fill missing numerical values
    for col in data.select_dtypes(include="number").columns:
        data[col] = data[col].fillna(data[col].median())

    # Fill missing text values
    for col in data.select_dtypes(include="object").columns:
        if data[col].isnull().any():
            data[col] = data[col].fillna(data[col].mode()[0])

    return data


# Clean Dataset
cleaned_df = clean_data(df)

print("Cleaned Dataset Shape:", cleaned_df.shape)

# Save cleaned dataset
cleaned_df.to_csv(
    os.path.join(OUTPUT_DIR, "cleaned_data.csv"),
    index=False
)


# 1. Department Student Count Chart
plt.figure(figsize=(8, 5))
cleaned_df["Department"].value_counts().plot(kind="bar")
plt.title("Department Student Count")
plt.xlabel("Department")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "department_student_count.png"))
plt.close()


# 2. Marks Distribution Chart
plt.figure(figsize=(8, 5))
plt.hist(cleaned_df["Marks"], bins=15)
plt.title("Marks Distribution")
plt.xlabel("Marks")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "marks_distribution.png"))
plt.close()


# 3. Department-wise Average Marks
dept_avg = cleaned_df.groupby("Department")["Marks"].mean()

plt.figure(figsize=(8, 5))
dept_avg.plot(kind="bar")
plt.title("Average Marks by Department")
plt.xlabel("Department")
plt.ylabel("Average Marks")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "average_marks.png"))
plt.close()


# 4. Generate EDA Report
with open(
    os.path.join(OUTPUT_DIR, "Final_EDA_Report.txt"),
    "w"
) as file:

    file.write("AUTOMATED EDA REPORT\n")
    file.write("=" * 40 + "\n\n")

    file.write(f"Total Records: {len(cleaned_df)}\n")
    file.write(f"Total Columns: {len(cleaned_df.columns)}\n\n")

    file.write("Missing Values:\n")
    file.write(cleaned_df.isnull().sum().to_string())

    file.write("\n\nStatistical Summary:\n")
    file.write(cleaned_df.describe().to_string())

    file.write("\n\nDepartment-wise Average Marks:\n")
    file.write(dept_avg.to_string())


# Final Message
print("\nProject Completed Successfully!")
print("All files saved in:", OUTPUT_DIR)