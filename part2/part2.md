# Part 2 — Python for Data Science: Essential Tools and Idioms

Welcome to Part 2! If Part 1 answered "what is data science?" and "why does it matter?", this part answers "how do I actually do it?" You'll learn the essential Python tools that data scientists use every day: pandas for working with tables, NumPy for fast numerical operations, and Jupyter for interactive exploration.

By the end of this post, you'll have:
- A working Python data science environment
- Hands-on experience with pandas and NumPy
- Knowledge of clean coding patterns that will save you time
- A well-organized project structure that scales

This isn't just a tutorial—it's about building good habits from day one. The patterns you learn here will serve you throughout your data science journey.

---

## Why Python for Data Science?

Python has become the de facto language for data science, and for good reasons:

**1. Huge Ecosystem**  
Python has mature, battle-tested libraries for every data science task:
- **pandas**: Think of it as "Excel + SQL + Python" for working with tables
- **NumPy**: Fast numerical computing with n-dimensional arrays
- **scikit-learn**: Machine learning algorithms that work out of the box
- **Matplotlib/Seaborn/Plotly**: Visualization libraries for every need

**2. Fast Path from Prototype to Production**  
You can start exploring in a Jupyter notebook, then use the same Python code to build APIs (FastAPI), data pipelines (Airflow/Prefect), or production services. No need to rewrite everything in a different language.

**3. Universal Connectivity**  
Almost every data source has a Python client: databases (PostgreSQL, MySQL, MongoDB), cloud storage (S3, GCS, Azure), APIs (REST, GraphQL), and data warehouses (Snowflake, BigQuery, Redshift). You can connect to anything.

**4. Readable and Beginner-Friendly**  
Python's syntax is clean and readable, making it easier to write maintainable code. The learning curve is gentler than languages like R or Scala, while still being powerful enough for production systems.

**5. Strong Community**  
With millions of users, you'll find answers to almost any question on Stack Overflow, detailed tutorials, and active open-source projects. When you're stuck, help is usually a Google search away.

**Note:** While R is excellent for statistics and Julia is fast for numerical computing, Python's versatility and ecosystem make it the best choice for most data science work today.

---

## Core Tools at a Glance

Here are the essential tools you'll use daily as a data scientist:

| Tool | Purpose | When to Use It |
|:--- | :--- | :--- |
| **pandas** | Tabular data (DataFrames), joins, groupby, IO | Loading CSVs, cleaning data, aggregations, merging tables |
| **NumPy** | Fast n-dimensional arrays and math | Vectorized operations, mathematical computations, working with arrays |
| **JupyterLab** | Interactive notebooks for exploration | Data exploration, prototyping, sharing analyses with code + results |
| **Matplotlib/Seaborn** | Plotting basics and statistical visuals | Creating charts, visualizing distributions, exploratory data analysis |
| **VS Code** (optional) | IDE for refactoring and debugging | Writing production code, debugging, version control integration |

**Key Insight:** pandas is built on top of NumPy, so when you use pandas, you're automatically getting NumPy's speed. Jupyter notebooks are perfect for exploration, but when code gets complex, move it to `.py` files in your `src/` folder.

---

## Learning Goals
- Set up a reproducible Python environment and Jupyter workspace (so your notebook runs the same next week).
- Load and inspect tabular data with pandas; use NumPy for fast array math.
- Apply clean code patterns: tidy data, `assign`, `pipe`, `query`, and explicit dtypes.
- Keep a project folder organized so future you (and teammates) can debug quickly.
- Know what “good enough” exploration looks like before you jump to modeling.

---

## Setup: Environment and Dependencies

Setting up your environment correctly from the start prevents countless headaches later. Here's how to do it right:

### Step 1: Install Python

Install Python 3.11 or newer. Check your version:
```bash
python3 --version
```

**Why version matters:** Different Python versions can behave differently. Using a consistent version (especially 3.11+) ensures your code works the same way on your machine, your teammate's machine, and in production.

### Step 2: Create a Virtual Environment

A virtual environment isolates your project's dependencies from other Python projects. This prevents conflicts and makes your setup reproducible.

```bash
# Create a virtual environment named .venv
python3 -m venv .venv

# Activate it (macOS/Linux)
source .venv/bin/activate

# On Windows, use:
# .venv\Scripts\activate

# Upgrade pip to the latest version
pip install -U pip

# Install essential packages
pip install pandas numpy jupyterlab matplotlib seaborn
```

**What just happened?** You created an isolated Python environment and installed the core data science libraries. The `(.venv)` prefix in your terminal indicates the environment is active.

### Step 3: Using the Makefile (Recommended)

If you're in the `part2/notebooks/` directory, you can use the provided Makefile:

```bash
make install    # Creates .venv and installs from requirements.txt
make notebook    # Launches JupyterLab
```

This is faster and ensures everyone uses the same package versions.

### Step 4: Launch JupyterLab

```bash
jupyter lab
```

This opens JupyterLab in your browser. You'll see a file browser where you can navigate to your notebooks.

### Step 5: Optional VS Code Setup

If you prefer VS Code (great for debugging and refactoring):
1. Install the Python extension and Jupyter extension
2. Open the Command Palette (Cmd+Shift+P / Ctrl+Shift+P)
3. Select "Python: Select Interpreter"
4. Choose `.venv/bin/python` (your virtual environment)

### Alternative: Conda

If you prefer Conda (common in data science teams):
```bash
conda create -n ds python=3.11 pandas numpy jupyterlab seaborn
conda activate ds
```

**Virtual Environment vs Conda:** Virtual environments (venv) are simpler and built into Python. Conda is more powerful (can manage non-Python dependencies) but heavier. For most projects, venv is sufficient.

---

## Quick Data Check: pandas + NumPy in Action

Let's work through a complete example that demonstrates the core pandas and NumPy patterns you'll use daily. This mirrors a real-world task: analyzing sales data to understand which customer segments drive the most revenue.

**The Task:** We have two CSV files:
- `orders.csv`: Transaction data with order IDs, customer IDs, dates, products, quantities, and prices
- `customers.csv`: Customer attributes including segment (Enterprise, SMB, Consumer) and country

**The Goal:** Join these datasets, calculate revenue per order, and summarize by customer segment to answer: "Which customer segment drives the most revenue?"

### Step-by-Step Code Walkthrough

```python
import pandas as pd
import numpy as np

# Step 1: Load the data
# parse_dates ensures dates are read as datetime objects, not strings
orders = pd.read_csv("notebooks/orders.csv", parse_dates=["order_date"])
customers = pd.read_csv("notebooks/customers.csv")

# Inspect what we loaded
print("Orders shape:", orders.shape)
print("Customers shape:", customers.shape)
print("\nFirst few orders:")
print(orders.head())
```

**What's happening:** We're loading CSV files into pandas DataFrames. `parse_dates` is crucial—without it, dates would be strings, making date operations impossible.

```python
# Step 2: Set proper data types
# Converting to 'category' saves memory and makes operations faster
# Categories are perfect for columns with repeated values (like product names)
orders["product"] = orders["product"].astype("category")
customers["segment"] = customers["segment"].astype("category")

# Step 3: Data quality checks
# Assertions catch bad data early—fail fast is better than silent corruption
assert orders["quantity"].ge(0).all(), "Found negative quantities!"
assert orders["price"].ge(0).all(), "Found negative prices!"

# Check for missing values
print("\nMissing values:")
print(orders.isnull().sum())
```

**Why this matters:** Setting proper dtypes prevents surprises later. Categories are memory-efficient for repeated strings. Assertions are your first line of defense against bad data.

```python
# Step 4: Calculate revenue per order
# Using 'assign' keeps the code readable and allows method chaining
orders = orders.assign(order_revenue=lambda d: d["quantity"] * d["price"])

# Verify the calculation
print("\nRevenue calculation check:")
print(orders[["order_id", "quantity", "price", "order_revenue"]].head())
```

**The `assign` pattern:** Instead of `orders["order_revenue"] = orders["quantity"] * orders["price"]`, we use `assign`. This is more readable and works better with method chaining (as you'll see later).

```python
# Step 5: Join customer information to orders
# Left join preserves all orders, even if customer info is missing
orders = orders.merge(customers, on="customer_id", how="left")

# Check the result
print("\nAfter join:")
print(orders[["order_id", "customer_id", "segment", "order_revenue"]].head())
```

**Join types explained:**
- `how="left"`: Keep all rows from the left DataFrame (orders). If a customer_id has no match in customers, segment will be NaN.
- `how="inner"`: Only keep rows where customer_id exists in both DataFrames.
- `how="right"`: Keep all rows from the right DataFrame (customers).

For this analysis, left join ensures we don't lose any orders.

```python
# Step 6: Summarize by customer segment
summary = (
    orders.groupby("segment")
          .agg(
              orders=("order_id", "count"),           # Count of orders
              revenue=("order_revenue", "sum"),        # Total revenue
              avg_order_value=("order_revenue", "mean"),  # Average order value
          )
          .sort_values("revenue", ascending=False)    # Sort by revenue (highest first)
)

print("\nRevenue Summary by Segment:")
print(summary)
```

**Breaking down the aggregation:**
- `groupby("segment")`: Group all rows by customer segment
- `.agg(...)`: Apply multiple aggregations at once
  - `orders=("order_id", "count")`: Count unique order IDs (creates a column named "orders")
  - `revenue=("order_revenue", "sum")`: Sum all revenue (creates a column named "revenue")
  - `avg_order_value=("order_revenue", "mean")`: Calculate mean revenue (creates "avg_order_value")
- `.sort_values(...)`: Sort the result by revenue, highest first

**Expected Output:**
```
            orders  revenue  avg_order_value
segment
Enterprise        4   651.00          162.75
SMB               5   385.50           77.10
Consumer          1    66.00           66.00
```

**Interpretation:** Enterprise customers have fewer orders (4) but much higher average order value ($162.75), driving the most total revenue ($651). SMB customers have more orders (5) but lower average value ($77.10). This insight could inform marketing strategy.

```python
# Step 7: NumPy example - Standardize revenue with z-scores
# Z-scores help identify outliers: values > 2 or < -2 are unusual
orders["revenue_z"] = (
    orders["order_revenue"] - orders["order_revenue"].mean()
) / orders["order_revenue"].std(ddof=0)

# Show orders with unusual revenue (z-score > 1.5 or < -1.5)
print("\nUnusual orders (|z-score| > 1.5):")
unusual = orders[orders["revenue_z"].abs() > 1.5]
print(unusual[["order_id", "product", "order_revenue", "revenue_z"]])
```

**What are z-scores?** A z-score tells you how many standard deviations a value is from the mean:
- z-score = 0: Exactly average
- z-score = 2: Two standard deviations above average (unusually high)
- z-score = -2: Two standard deviations below average (unusually low)

**Why use z-scores?** They help identify outliers, create buckets (e.g., "high-value orders"), or standardize features for machine learning.

### Key Takeaways from This Example

1. **Always parse dates explicitly** - Prevents string vs. datetime confusion
2. **Set proper dtypes** - Categories save memory; correct types prevent bugs
3. **Use assertions for data quality** - Catch problems early
4. **`assign` is cleaner than direct assignment** - Better for method chaining
5. **Left joins preserve all rows** - Important when you can't afford to lose data
6. **Groupby + agg is powerful** - One line can compute multiple statistics
7. **Z-scores help identify patterns** - Standardization reveals outliers and patterns

---

## Companion Notebook
- Path: `part2/notebooks/part2-example.ipynb`.
- Run with the Makefile: `make install` (first time) then `make notebook` and open the notebook.
- Without Makefile: `jupyter lab part2/notebooks/part2-example.ipynb` (use your activated environment).
- Check kaggle here [part2](https://www.kaggle.com/code/marslan188/part2-example-kaggle)

---

## Idiomatic pandas Patterns

These patterns will make your code cleaner, more readable, and easier to maintain. Learn them early—they'll save you hours of debugging.

### 1. `assign`: Add Columns Without Breaking Chains

**The Problem:** Direct assignment (`df["new_col"] = ...`) breaks method chaining and makes code harder to read.

**The Solution:** Use `assign` to add columns while keeping chains intact.

```python
# ❌ Bad: Breaks method chaining
orders["order_revenue"] = orders["quantity"] * orders["price"]
high_value = orders[orders["order_revenue"] > 200]

# ✅ Good: Clean method chain
high_value = (
    orders
    .assign(order_revenue=lambda d: d["quantity"] * d["price"])
    .query("order_revenue > 200")
)
```

**Why `lambda d`?** The `d` refers to the DataFrame at that point in the chain. This allows you to reference columns you just created.

### 2. `pipe`: Encapsulate Reusable Transformations

**The Problem:** Complex transformations make chains hard to read.

**The Solution:** Extract transformations into functions and use `pipe` to apply them.

```python
def add_order_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate revenue per order."""
    return df.assign(order_revenue=lambda d: d["quantity"] * d["price"])

def add_discount(df: pd.DataFrame, discount_rate: float = 0.1) -> pd.DataFrame:
    """Apply discount to order revenue."""
    return df.assign(
        discount=lambda d: d["order_revenue"] * discount_rate,
        final_revenue=lambda d: d["order_revenue"] - d["discount"]
    )

# Clean, readable chain
result = (
    orders
    .pipe(add_order_revenue)
    .pipe(add_discount, discount_rate=0.15)  # Can pass arguments
    .query("final_revenue > 200")
    .groupby("product")["final_revenue"]
    .mean()
)
```

**Benefits:** 
- Reusable functions can be tested independently
- Chains remain readable even with complex logic
- Functions can be moved to `src/` modules later

### 3. `query`: Readable Filtering

**The Problem:** Boolean indexing (`df[df["col"] > 100]`) gets messy with multiple conditions.

**The Solution:** Use `query` for cleaner, more readable filters.

```python
# ❌ Hard to read
high_value = orders[(orders["order_revenue"] > 200) & (orders["quantity"] > 1)]

# ✅ Much clearer
high_value = orders.query("order_revenue > 200 and quantity > 1")

# Works with variables too
min_revenue = 200
high_value = orders.query("order_revenue > @min_revenue")  # @ references Python variable
```

**When to use `query`:** Simple to moderate filters. For very complex logic, boolean indexing might be clearer.

### 4. Explicit dtypes: Avoid Silent Conversions

**The Problem:** pandas sometimes guesses wrong, leading to unexpected behavior.

**The Solution:** Always set dtypes explicitly.

```python
# ❌ Risky: pandas might guess wrong
orders = pd.read_csv("orders.csv")

# ✅ Safe: Explicit types
orders = pd.read_csv(
    "orders.csv",
    parse_dates=["order_date"],  # Parse dates explicitly
    dtype={
        "product": "category",    # Use categories for repeated strings
        "quantity": "int32",      # Use int32 instead of int64 to save memory
    }
)

# Or set after loading
orders["product"] = orders["product"].astype("category")
orders["order_date"] = pd.to_datetime(orders["order_date"])
```

**Why categories?** For columns with repeated values (like product names, countries), categories use much less memory and are faster for operations.

### 5. `value_counts` for Quick Proportions

**The Problem:** Manually calculating proportions is verbose.

**The Solution:** Use `value_counts(normalize=True)`.

```python
# ❌ Verbose
segment_counts = orders["segment"].value_counts()
segment_proportions = segment_counts / len(orders)

# ✅ One line
segment_proportions = orders["segment"].value_counts(normalize=True)

# With sorting
segment_proportions = orders["segment"].value_counts(normalize=True).sort_index()
```

### 6. Method Chaining: Read Top to Bottom

**The Pattern:** Chain operations to create a readable pipeline.

```python
# Complete example combining multiple patterns
summary = (
    orders
    .pipe(add_order_revenue)                    # Add revenue column
    .merge(customers, on="customer_id", how="left")  # Join customer data
    .query("order_revenue > 100")               # Filter high-value orders
    .groupby(["segment", "country"])             # Group by multiple columns
    .agg(
        total_revenue=("order_revenue", "sum"),
        avg_revenue=("order_revenue", "mean"),
        order_count=("order_id", "nunique"),     # Count unique orders
    )
    .sort_values("total_revenue", ascending=False)
    .reset_index()                               # Convert index back to column
)

print(summary)
```

**Readability tip:** Each line does one thing, and you read from top to bottom. This is much easier to understand than scattered assignments.

### Complete Example: Putting It All Together

```python
def add_order_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate revenue per order."""
    return df.assign(order_revenue=lambda d: d["quantity"] * d["price"])

def add_revenue_tier(df: pd.DataFrame) -> pd.DataFrame:
    """Categorize orders by revenue tier."""
    return df.assign(
        revenue_tier=lambda d: pd.cut(
            d["order_revenue"],
            bins=[0, 50, 200, float("inf")],
            labels=["Low", "Medium", "High"]
        )
    )

# Clean, readable pipeline
high_value_summary = (
    orders
    .pipe(add_order_revenue)
    .pipe(add_revenue_tier)
    .query("revenue_tier == 'High'")
    .merge(customers, on="customer_id", how="left")
    .groupby("segment")["order_revenue"]
    .agg(["sum", "mean", "count"])
    .sort_values("sum", ascending=False)
)

print(high_value_summary)
```

This example demonstrates all the patterns working together: `pipe` for transformations, `query` for filtering, `merge` for joins, and method chaining for readability.

---

## Notebook Hygiene and Habits

Notebooks are powerful for exploration, but they can become messy quickly. These habits will keep your notebooks clean, reproducible, and shareable.

### 1. Start with a Clear Structure

Every notebook should begin with:

```python
# Cell 1: Imports (group related imports)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Cell 2: Configuration
pd.set_option("display.max_columns", 20)  # Show more columns
pd.set_option("display.precision", 2)     # Round numbers
sns.set_style("whitegrid")                # Set plot style

# Cell 3: Constants and paths
DATA_DIR = Path("data")
RANDOM_SEED = 42  # For reproducibility

# Cell 4: Markdown cell explaining the question
# "Which customer segments drive the most revenue, and why?"
```

**Why this matters:** Clear structure makes notebooks easy to navigate and understand, even months later.

### 2. Use Markdown Cells Liberally

Every major section should have a Markdown cell explaining:
- What you're doing
- Why you're doing it
- What you expect to find

```markdown
## Data Quality Checks

Before analysis, we need to verify:
1. No negative quantities or prices
2. All required columns are present
3. Date ranges are reasonable
```

**Tip:** Use Markdown headers (`##`, `###`) to create a table of contents that Jupyter can navigate.

### 3. Pin Random Seeds for Reproducibility

```python
# Always set random seeds
np.random.seed(RANDOM_SEED)

# When sampling
sample = df.sample(n=100, random_state=RANDOM_SEED)

# When splitting data
from sklearn.model_selection import train_test_split
X_train, X_test = train_test_split(X, random_state=RANDOM_SEED)
```

**Why:** Without random seeds, your results will differ each time you run the notebook. Seeds make results reproducible.

### 4. Keep Side Effects Contained

```python
# ❌ Bad: Writing to repo root
df.to_csv("output.csv")

# ✅ Good: Organized output
OUTPUT_DIR = Path("reports")
df.to_csv(OUTPUT_DIR / "revenue_summary.csv")
plt.savefig(OUTPUT_DIR / "revenue_by_segment.png")
```

**Organization tip:** Create folders like `data/raw/`, `data/processed/`, `reports/figures/`, `reports/tables/` to keep outputs organized.

### 5. Restart-and-Run-All Before Sharing

Before committing or sharing a notebook:
1. Go to "Kernel" → "Restart & Run All"
2. If any cell fails, fix it
3. Never commit notebooks with errors

**Why:** Notebooks can have hidden state. Restart-and-run-all ensures the notebook works from scratch.

### 6. Move Complex Logic to Functions

When a notebook cell gets long or complex:

```python
# ❌ Bad: 50 lines of code in a notebook cell
# Complex data transformation logic here...

# ✅ Good: Move to a function
from src.data_processing import clean_orders, calculate_metrics

cleaned = clean_orders(orders)
metrics = calculate_metrics(cleaned)
```

**When to extract:**
- Functions longer than ~10 lines
- Logic used in multiple notebooks
- Complex transformations that need testing

### 7. Document Assumptions

```python
# Assumption: Orders with quantity = 0 are cancelled orders
# We exclude them from revenue calculations
active_orders = orders.query("quantity > 0")

# Assumption: Missing customer segments are "Unknown"
# We'll treat them as a separate segment for analysis
orders["segment"] = orders["segment"].fillna("Unknown")
```

**Why:** Future you (or teammates) will wonder why you made certain decisions. Documenting assumptions prevents confusion.

### 8. Use Descriptive Variable Names

```python
# ❌ Unclear
x = orders.groupby("s")["r"].sum()

# ✅ Clear
revenue_by_segment = orders.groupby("segment")["order_revenue"].sum()
```

### 9. Clean Up Before Committing

Remove:
- Cells with failed experiments
- Print statements used for debugging
- Temporary variables that aren't needed
- Large data outputs (save to files instead)

**Tip:** Use "Cell" → "All Output" → "Clear" to remove all outputs before committing (keeps diffs clean).

### 10. Version Control Best Practices

```bash
# Add to .gitignore
*.ipynb_checkpoints/
data/
reports/figures/*.png
```

**Why:** Checkpoints are temporary files. Large outputs bloat your repo. Only commit the notebook itself and small sample outputs.

---

## Common Pitfalls to Avoid Early

These mistakes are easy to make and can cause subtle bugs. Learn to avoid them now.

### 1. Silent Type Coercion

**The Problem:** pandas sometimes converts types silently, leading to unexpected behavior.

```python
# ❌ Risky: pandas might read dates as strings
orders = pd.read_csv("orders.csv")
# orders["order_date"] is now a string, not a datetime!

# ✅ Safe: Always parse dates explicitly
orders = pd.read_csv("orders.csv", parse_dates=["order_date"])

# Always check dtypes after loading
print(orders.dtypes)
```

**Common issues:**
- Dates read as strings (can't do date operations)
- Numbers read as strings (can't do math)
- Categories read as objects (uses more memory)

**Fix:** Always inspect `df.dtypes` after loading and set types explicitly.

### 2. Chained Indexing (The SettingWithCopyWarning)

**The Problem:** Chained indexing can create copies instead of views, leading to confusing behavior.

```python
# ❌ Dangerous: Might not modify the original DataFrame
orders[orders["quantity"] > 0]["order_revenue"] = 0  # SettingWithCopyWarning!

# ✅ Safe: Use .loc for filtering + assignment
orders.loc[orders["quantity"] > 0, "order_revenue"] = 0

# ✅ Even better: Use assign (avoids the issue entirely)
orders = orders.assign(
    order_revenue=lambda d: np.where(d["quantity"] > 0, 0, d["order_revenue"])
)
```

**Why this happens:** pandas can't always tell if you want to modify the original or a copy. `.loc` makes your intent clear.

### 3. Skipping Data Quality Checks

**The Problem:** Bad data leads to bad results, but errors might not show up until much later.

```python
# ❌ Risky: No validation
orders = pd.read_csv("orders.csv")
summary = orders.groupby("segment")["revenue"].sum()

# ✅ Safe: Validate early
orders = pd.read_csv("orders.csv")

# Quick assertions catch problems fast
assert orders["quantity"].ge(0).all(), "Found negative quantities!"
assert orders["price"].gt(0).all(), "Found zero or negative prices!"
assert orders["order_date"].notna().all(), "Found missing dates!"

# Check for duplicates
assert orders["order_id"].is_unique, "Found duplicate order IDs!"

# Check expected columns
required_cols = ["order_id", "customer_id", "order_date", "quantity", "price"]
assert set(required_cols) <= set(orders.columns), "Missing required columns!"
```

**Fail fast principle:** It's better to get an error immediately than to produce wrong results silently.

### 4. Mixing Raw and Cleaned Data

**The Problem:** It's easy to lose track of which version of data you're using.

```python
# ❌ Confusing: Which version is this?
orders = pd.read_csv("orders.csv")
orders = orders.dropna()
orders = orders[orders["quantity"] > 0]
# Is this raw or cleaned? Hard to tell!

# ✅ Clear: Use descriptive filenames
orders_raw = pd.read_csv("data/raw/orders.csv")
orders_clean = (
    orders_raw
    .dropna()
    .query("quantity > 0")
)
orders_clean.to_parquet("data/processed/orders_clean.parquet")
```

**File naming convention:**
- `data/raw/orders.csv` - Original, unmodified data
- `data/interim/orders_clean.parquet` - Cleaned but not yet feature-engineered
- `data/processed/orders_features.parquet` - Ready for modeling

### 5. Forgetting to Reset Index After groupby

**The Problem:** After `groupby().agg()`, the grouped column becomes the index, which can cause issues.

```python
# ❌ Index is "segment", not a column
summary = orders.groupby("segment")["revenue"].sum()
# Can't easily merge this with other DataFrames

# ✅ Reset index to make it a column
summary = (
    orders.groupby("segment")["revenue"]
    .sum()
    .reset_index()  # Now "segment" is a column again
)
```

### 6. Not Handling Missing Values Explicitly

**The Problem:** Missing values can break operations silently or produce wrong results.

```python
# ❌ Risky: What if there are NaNs?
avg_revenue = orders["revenue"].mean()  # Returns NaN if any value is missing

# ✅ Safe: Handle missing values explicitly
avg_revenue = orders["revenue"].mean()  # Or use .mean(skipna=True)
print(f"Missing values: {orders['revenue'].isna().sum()}")

# Or fill/drop based on your needs
orders_clean = orders.dropna(subset=["revenue"])  # Drop rows with missing revenue
# OR
orders_clean = orders.fillna({"revenue": 0})  # Fill with 0 (if that makes sense)
```

### 7. Using `inplace=True` in Chains

**The Problem:** `inplace=True` returns `None`, breaking method chains.

```python
# ❌ Breaks chaining
orders.dropna(inplace=True)  # Returns None!
orders = orders.dropna(inplace=True)  # Wrong! orders is now None

# ✅ Works with chaining
orders = orders.dropna()
```

**Rule:** Avoid `inplace=True` when you want to chain operations. Use it only for standalone operations.

### 8. Not Specifying `how` in Merges

**The Problem:** Default merge behavior might not be what you expect.

```python
# ❌ Unclear: What type of join is this?
result = orders.merge(customers, on="customer_id")

# ✅ Explicit: Makes intent clear
result = orders.merge(customers, on="customer_id", how="left")  # Keep all orders
```

**Join types reminder:**
- `how="left"`: Keep all rows from left DataFrame (orders)
- `how="inner"`: Keep only matching rows (default, but be explicit!)
- `how="right"`: Keep all rows from right DataFrame (customers)
- `how="outer"`: Keep all rows from both

### Quick Reference: Red Flags

Watch out for these warning signs:
- `SettingWithCopyWarning` → Use `.loc` or `assign`
- Unexpected `NaN` values → Check for missing data explicitly
- Type errors → Inspect `df.dtypes` and set types explicitly
- Wrong results → Add assertions to validate data
- Confusing variable names → Use descriptive names
- Long notebook cells → Extract to functions

**Golden rule:** When in doubt, be explicit. Explicit type conversions, explicit join types, and explicit data validation will save you hours of debugging.

---

## Workspace Structure (Simple Starter)

A well-organized project structure makes your work easier to navigate, share, and maintain. Here's a starter structure that scales:

```
project-root/
├── data/
│   ├── raw/           # Original, unmodified data (never edit these!)
│   ├── interim/       # Cleaned data, intermediate processing steps
│   └── processed/     # Final datasets ready for modeling
├── notebooks/
│   ├── 01-eda.ipynb           # Exploratory data analysis
│   ├── 02-feature-engineering.ipynb
│   └── 03-modeling.ipynb
├── src/                # Reusable Python modules
│   ├── __init__.py
│   ├── data_processing.py
│   ├── features.py
│   └── models.py
├── reports/
│   ├── figures/        # Saved plots
│   └── tables/         # Exported tables
├── env/                # Environment files
│   ├── requirements.txt
│   └── conda.yml
├── .gitignore
├── Makefile            # Common commands
└── README.md
```

### Directory Purposes

**`data/raw/`** - Original data files, never modified. This is your source of truth. If you need to clean data, save cleaned versions elsewhere.

**`data/interim/`** - Intermediate processing steps. For example:
- `orders_clean.parquet` - Missing values handled, outliers removed
- `orders_merged.parquet` - Joined with customer data

**`data/processed/`** - Final datasets ready for modeling:
- `orders_features.parquet` - All features engineered, ready for ML

**`notebooks/`** - Exploratory analysis. Use numbered prefixes to show workflow:
- `01-eda.ipynb` - Initial exploration
- `02-feature-engineering.ipynb` - Creating features
- `03-modeling.ipynb` - Model training

**`src/`** - Reusable code. When notebook code gets complex, move it here:
```python
# In src/data_processing.py
def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean order data: handle missing values, remove outliers."""
    # ... implementation

# In notebook
from src.data_processing import clean_orders
orders_clean = clean_orders(orders)
```

**`reports/`** - Outputs you want to share:
- Figures for presentations
- Tables for reports
- Model evaluation metrics

### Best Practices

**1. Version Control Your Dependencies**

```bash
# Generate requirements.txt with exact versions
pip freeze > requirements.txt

# Or use poetry for better dependency management
poetry init
poetry add pandas numpy jupyterlab
poetry export -f requirements.txt --output requirements.txt
```

**Why:** Exact versions ensure everyone (and production) uses the same package versions.

**2. Use Descriptive Notebook Names**

```python
# ❌ Unclear
analysis.ipynb
notebook2.ipynb

# ✅ Clear
01-explore-orders-data.ipynb
02-calculate-revenue-by-segment.ipynb
03-build-churn-model.ipynb
```

**3. Keep Data Out of Git (Usually)**

Add to `.gitignore`:
```
# Data (unless tiny samples)
data/raw/
data/interim/
data/processed/

# Notebook checkpoints
*.ipynb_checkpoints/

# Python
__pycache__/
*.pyc
.venv/
```

**Exception:** Small sample datasets (< 1MB) can be versioned for examples.

**4. Use a Makefile for Common Tasks**

```makefile
# Makefile
.PHONY: install notebook lint test clean

install:
	python3 -m venv .venv
	.venv/bin/pip install -U pip
	.venv/bin/pip install -r env/requirements.txt

notebook:
	jupyter lab

lint:
	flake8 src/
	black --check src/

test:
	pytest tests/

clean:
	find . -type d -name __pycache__ -exec rm -r {} +
	find . -type f -name "*.pyc" -delete
```

**Usage:**
```bash
make install    # Set up environment
make notebook   # Launch Jupyter
make lint       # Check code quality
```

**5. Document Your Project**

Create a `README.md`:
```markdown
# Revenue Analysis Project

## Setup
```bash
make install
make notebook
```

## Data
- Raw data: `data/raw/orders.csv`
- Processed: `data/processed/orders_features.parquet`

## Notebooks
1. `01-eda.ipynb` - Initial exploration
2. `02-feature-engineering.ipynb` - Feature creation
3. `03-modeling.ipynb` - Model training
```

### Scaling Up

As projects grow:
- Add `tests/` for unit tests
- Add `scripts/` for one-off data processing scripts
- Add `config/` for configuration files
- Consider `dvc` (Data Version Control) for large datasets
- Consider `pre-commit` hooks for code quality

**Remember:** Start simple, add structure as needed. Don't over-engineer a small project, but do organize from the start.

---

## Practical Checklist

Use this checklist to ensure your data science projects follow best practices:

### Environment Setup
- ✅ Version control your environment (`requirements.txt` or `poetry.lock`)
- ✅ Use virtual environments (`.venv` or Conda) to isolate dependencies
- ✅ Pin exact package versions for reproducibility
- ✅ Document Python version requirements (e.g., Python 3.11+)

### Data Loading
- ✅ Enforce dtypes and date parsing on read
- ✅ Log shape and null counts immediately after loading
- ✅ Verify expected columns are present
- ✅ Check for duplicate IDs/keys if applicable

### Data Quality
- ✅ Start with assertions for data quality (non-negativity, ranges, categories)
- ✅ Fail fast: catch bad data early, not after hours of processing
- ✅ Document data quality issues and how you handled them
- ✅ Keep raw data untouched; save cleaned versions separately

### Code Quality
- ✅ Prefer method chains over scattered temporary variables
- ✅ Factor reusable steps into functions (move to `src/` when complex)
- ✅ Use descriptive variable names
- ✅ Add comments for non-obvious logic

### Performance
- ✅ Cache interim results to disk (`parquet` format) when reused
- ✅ Use `category` dtype for repeated strings to save memory
- ✅ Use `int32` instead of `int64` when values fit (saves memory)
- ✅ Profile slow operations to identify bottlenecks

### Organization
- ✅ Keep filenames stage-aware (e.g., `orders_clean.parquet`, `orders_features.parquet`)
- ✅ Use clear directory structure (`data/raw/`, `data/processed/`, etc.)
- ✅ Number notebooks to show workflow (`01-eda.ipynb`, `02-modeling.ipynb`)

### Documentation
- ✅ Document assumptions in Markdown cells next to code
- ✅ Explain "why" not just "what" in comments
- ✅ Include a README with setup instructions
- ✅ Document data sources and update frequencies

### Before Modeling
- ✅ Have a crisp business question and success metric
- ✅ Code follows the question, not the other way around
- ✅ Understand your data before building models
- ✅ Establish baselines before adding complexity

### Sharing & Collaboration
- ✅ Restart-and-run-all before committing notebooks
- ✅ Remove failed experiments and debug prints
- ✅ Clear outputs before committing (keeps diffs clean)
- ✅ Use `.gitignore` for data, checkpoints, and outputs

**Pro tip:** Print this checklist and refer to it when starting new projects. Good habits compound over time!

---

## Key Takeaways

Before moving to Part 3, let's recap what you've learned:

1. **Python is the right choice** for data science due to its ecosystem, versatility, and community.

2. **Virtual environments are essential** - They keep dependencies isolated and projects reproducible.

3. **pandas + NumPy are your core tools** - Master these before moving to ML libraries.

4. **Idiomatic patterns matter** - `assign`, `pipe`, `query`, and method chaining make code readable and maintainable.

5. **Data quality checks are non-negotiable** - Assertions and explicit type checking catch problems early.

6. **Organization scales** - A clean project structure makes collaboration and maintenance easier.

7. **Notebooks are for exploration** - Move complex logic to functions in `src/` modules.

---

## What's Next (Preview of Part 3)

Now that you're comfortable with pandas and NumPy, Part 3 tackles the reality of real-world data: it's messy.

**In Part 3, you'll learn:**
- **Handling missing values systematically** - When to drop, when to fill, and how to choose fill strategies
- **Detecting and handling outliers** - Statistical methods and domain knowledge
- **Encoding categorical variables** - One-hot encoding, label encoding, and when to use each
- **Feature engineering fundamentals** - Creating new features from existing data
- **Practical pandas pipelines** - Building reusable cleaning pipelines for messy, real-world data

You'll work with intentionally messy datasets and learn to clean them systematically. This is where the real data science work begins—most of your time will be spent here, not in modeling!

Ready to get your hands dirty with real-world data cleaning?
