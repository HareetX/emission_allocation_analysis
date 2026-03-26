import os

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.linear_model import LinearRegression


def train_linear_regression(X, y):


    model = LinearRegression()
    model.fit(X, y)
    return model


def evaluate_model(model, X, y):
    from sklearn.metrics import mean_squared_error, r2_score

    y_pred = model.predict(X)
    mse = mean_squared_error(y, y_pred)
    if len(y) > 1:
        r2 = r2_score(y, y_pred)
    else:
        r2 = float('nan')  # R^2 is not defined for a single sample

    return mse, r2


def cluster_wise_regression(X, Y, fine_labels, K, max_iter=100):
    unique_fine = np.unique(fine_labels)

    coarse_assignment = {f: np.random.randint(0, K) for f in unique_fine}

    for iteration in range(max_iter):
        # M-Step: 对每个粗分类拟合一条直线
        models = {}
        for k in range(K):
            # 找出当前属于粗分类 k 的所有精分类
            assigned_fines = [f for f, c in coarse_assignment.items() if c == k]
            if not assigned_fines: continue

            # 聚合这些精分类的全部数据
            idx = np.isin(fine_labels, assigned_fines)
            X_k = X[idx].reshape(-1, 1)
            Y_k = Y[idx]

            # 拟合直线
            if len(X_k) > 1:
                models[k] = LinearRegression().fit(X_k, Y_k)

        # E-Step: 重新分配精分类
        changed = False
        for f in unique_fine:
            idx = (fine_labels == f)
            X_f = X[idx].reshape(-1, 1)
            Y_f = Y[idx]

            best_k = coarse_assignment[f]
            min_error = float('inf')

            # 计算该精分类在各个粗分类模型下的误差
            for k, model in models.items():
                error, _ = evaluate_model(model, X_f, Y_f)
                if error < min_error:
                    min_error = error
                    best_k = k

            if coarse_assignment[f] != best_k:
                coarse_assignment[f] = best_k
                changed = True

        if not changed:
            break # 收敛

    # 计算最终总误差
    total_error = 0
    for f in unique_fine:
        k = coarse_assignment[f]
        if k in models:
            idx = (fine_labels == f)
            error, _ = evaluate_model(models[k], X[idx].reshape(-1, 1), Y[idx])
            total_error += error

    return coarse_assignment, models, total_error


def plot_emissions_vs_allocation(cleaned_data, col_allocation, col_emissions, col_categories):
    # Boundary
    boudary_value = float("inf")
    cleaned_data = cleaned_data[(cleaned_data[col_allocation] < boudary_value) & (cleaned_data[col_emissions] < boudary_value)]
    allocation_amounts = cleaned_data[col_allocation]
    emissions_amounts = cleaned_data[col_emissions]

    print(f"Number of records used for plotting: {len(cleaned_data)}")

    # Plotting the emissions vs allocation in a chart
    # x-axis: "Allocation Amount"
    # y-axis: "Emissions Amount"
    # Each category (NACE Description) can be represented by different colors or markers
    os.makedirs("plots", exist_ok=True)

    plt.figure(figsize=(10, 6))

    plt.scatter(emissions_amounts, allocation_amounts, alpha=0.5)

    plt.title(f"Emissions vs Allocation (Overall)")
    plt.xlabel("Emissions Amount")
    plt.ylabel("Allocation Amount")

    plt.gca().set_aspect('equal', adjustable='box')  # Set equal aspect ratio

    min_val = min(emissions_amounts.min(), allocation_amounts.min())
    max_val = max(emissions_amounts.max(), allocation_amounts.max())

    margin = (max_val - min_val) * 0.05  # Add a margin of 5% on each side
    plt.xlim(min_val - margin, max_val + margin)
    plt.ylim(min_val - margin, max_val + margin)

    plt.grid()
    # plt.show()
    plt.savefig(f"plots/emissions_vs_allocation_Overall.png")
    plt.clf()  # Clear the figure for the next category

    categories = cleaned_data[col_categories].unique()
    for category in categories:
        category_data = cleaned_data[cleaned_data[col_categories] == category]

        emissions_amounts = category_data[col_emissions]
        allocation_amounts = category_data[col_allocation]

        plt.scatter(emissions_amounts, allocation_amounts, alpha=0.5)

        plt.title(f"Emissions vs Allocation ({category})")
        plt.xlabel("Emissions Amount")
        plt.ylabel("Allocation Amount")

        plt.gca().set_aspect('equal', adjustable='box')  # Set equal aspect ratio

        min_val = min(emissions_amounts.min(), allocation_amounts.min())
        max_val = max(emissions_amounts.max(), allocation_amounts.max())

        margin = (max_val - min_val) * 0.05  # Add a margin of 5% on each side
        plt.xlim(min_val - margin, max_val + margin)
        plt.ylim(min_val - margin, max_val + margin)

        plt.grid()
        # plt.show()
        plt.savefig(f"plots/emissions_vs_allocation_{category}.png")
        plt.clf()  # Clear the figure for the next category


def main():
    allocation_df = pd.read_csv("ukets-allocation-table-february-2026(Sheet1).csv")
    emissions_df = pd.read_csv("20250611_Compliance_Report_Emissions_and_Surrenders(Data).csv")

    year = 2025

    # Use "Permit ID"/"Permit ID or Monitoring Plan ID" as the key
    # Or use "Installation Name" and "Account Holder Name" as the key
    merged_df = pd.merge(
        allocation_df,
        emissions_df,
        left_on=["Permit ID", "Installation Name", "Account Holder Name"],
        right_on=["Permit ID or Monitoring plan ID", "Installation name", "Account Holder Name"],
        how="inner",
    )

    assert merged_df.shape[0] > 0, "No matching records found after merging. Please check the keys and data."
    assert merged_df.shape[0] < allocation_df.shape[0], "Merged DataFrame has more records than the allocation data. Please check for duplicates in the keys."
    assert merged_df.shape[0] < emissions_df.shape[0], "Merged DataFrame has more records than the emissions data. Please check for duplicates in the keys."

    col_allocation = f"(C) Allocation (Total) {year}"
    col_emissions = "Cumulative emissions" # f"Recorded emissions {year-1}"
    col_categories = "NACE Description"

    print(merged_df[[col_allocation, col_emissions, col_categories]].head())

    # Clean the data
    cleaned_data = merged_df[[col_allocation, col_emissions, col_categories]].copy()

    cleaned_data[col_allocation] = pd.to_numeric(cleaned_data[col_allocation].astype(str).str.replace(',', ''), errors="coerce")
    cleaned_data[col_emissions] = pd.to_numeric(cleaned_data[col_emissions].astype(str).str.replace(',', ''), errors="coerce")
    cleaned_data = cleaned_data.dropna()

    emissions_amounts = cleaned_data[col_emissions]
    allocation_amounts = cleaned_data[col_allocation]

    # plot_emissions_vs_allocation(cleaned_data, col_allocation, col_emissions, col_categories)

    # Train a linear regression model to predict emissions based on allocation
    X = cleaned_data[[col_emissions]].values
    y = cleaned_data[col_allocation].values

    model = train_linear_regression(X, y)
    print(f"Linear Regression Coefficient: {model.coef_[0]}")
    print(f"Linear Regression Intercept: {model.intercept_}")

    mse, r2 = evaluate_model(model, X, y)
    print(f"Mean Squared Error: {mse}")
    print(f"R^2 Score: {r2}")

    fine_labels = cleaned_data[col_categories].values
    errors = []
    for k in range(1, len(np.unique(fine_labels)) + 1):
        assignment, models, err = cluster_wise_regression(X, y, fine_labels, K=k)
        errors.append(err)
        print(f"K={k}, Total Error: {err}")


if __name__ == "__main__":
    main()
