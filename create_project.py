import os

project_name = "Customer_Churn_Prediction"

folders = ["data", "notebooks", "models"]
files = ["app.py", "requirements.txt"]

os.makedirs(project_name, exist_ok=True)

for folder in folders:
    os.makedirs(os.path.join(project_name, folder), exist_ok=True)

for file in files:
    path = os.path.join(project_name, file)

    with open(path, "w") as f:
        if file == "app.py":
            f.write("# Customer Churn Prediction Application\n")
        elif file == "requirements.txt":
            f.write(
                "pandas\nnumpy\nscikit-learn\nmatplotlib\n"
                "seaborn\nstreamlit\njoblib\n"
            )

print("Project structure created successfully!")
