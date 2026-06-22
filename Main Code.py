
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import minimize

warnings.filterwarnings("ignore", category=FutureWarning)

# =========================================================
# CẤU HÌNH
# =========================================================
folder_path = r"C:\Users\Minh Anh\OneDrive\Tài liệu\Graduation Thesis"  
file_name = "Model Output.xlsx"
file_path = os.path.join(folder_path, file_name)

main_sheet_name = "Price Component VN100"
benchmark_sheet_name = "Benchmark VN100"
risk_free_sheet_name = "Risk free rate"

# Khoảng thời gian nghiên cứu
full_start_date = "2020-01-01"
full_end_date   = "2025-12-31"

train_start = "2020-01-01"
train_end   = "2024-12-31"

test_start  = "2025-01-01"
test_end    = "2025-12-31"

# Tham số mô hình
min_obs_ratio = 0.95
num_simulations = 50000
target_return = 0.15
random_seed = 45
epsilon = 1e-8

# =========================================================
# CẤU HÌNH HÌNH VẼ CHO KHÓA LUẬN
# =========================================================
# Các hình được xuất trực tiếp từ model để đảm bảo tính nhất quán
# giữa dữ liệu, kết quả và nội dung khóa luận.
chart_output_dir = os.path.join(folder_path, "Charts")
chart_dpi = 300
chart_figsize = (10, 6)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 14,
})

# =========================================================
# CONSTRAINTS
# =========================================================
# Max weight từng cổ phiếu
max_weight_per_stock = 0.20


# =========================================================
# MOMENTUM FILTER
# =========================================================
# Ý nghĩa: trước khi tối ưu hóa Mean-Variance, chỉ giữ lại các cổ phiếu có xu hướng tốt.
# Momentum ở đây được tính bằng lợi suất tích lũy trong N tháng gần nhất của giai đoạn train.
use_momentum_filter = True
momentum_months = 6
top_momentum_stocks = 15

# =========================================================
# SMA200 FILTER - PHIÊN BẢN B: MOMENTUM + SMA200
# =========================================================
# Ý nghĩa: chỉ giữ các cổ phiếu có động lượng 6 tháng dương
# và giá đóng cửa điều chỉnh cuối kỳ train cao hơn SMA200.
# Sau đó mới chọn top N theo momentum để đưa vào Mean-Variance.
use_sma200_filter = True
sma200_window = 200
require_positive_momentum = True

# Sector cap benchmark gốc
benchmark_sector_caps = {
    "Consumer Discretionary": 0.0330,
    "Consumer Staples": 0.0824,
    "Energy": 0.0153,
    "Financials": 0.4915,
    "Health Care": 0.0016,
    "Industrials": 0.0592,
    "Information Technology": 0.0529,
    "Materials": 0.0880,
    "Real Estate": 0.1275,
    "Utilities": 0.0486,
}

# Buffer cộng thêm cho sector cap
sector_buffer = 0.05

# Sector cap cuối cùng = benchmark + buffer
sector_caps = {
    sector: min(cap + sector_buffer, 1.0)
    for sector, cap in benchmark_sector_caps.items()
}

# Nếu có sector ngoài danh sách cap:
# True  -> báo lỗi
# False -> bỏ qua constraint sector đó
strict_sector_cap = True

# Số mẫu danh mục khả thi để vẽ scatter frontier
num_feasible_samples = 50000


# =========================================================
# HÀM HỖ TRỢ
# =========================================================
def print_title(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def apply_chart_style(title: str, xlabel: str, ylabel: str, show_legend: bool = True):
    """Áp dụng style thống nhất cho tất cả hình trong khóa luận."""
    plt.title(title, fontweight="bold", pad=12)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.35)
    if show_legend:
        plt.legend(frameon=True, loc="best")
    plt.tight_layout()


def save_chart(file_name: str):
    """Lưu hình chất lượng cao để chèn vào Word/PDF."""
    os.makedirs(chart_output_dir, exist_ok=True)
    output_path = os.path.join(chart_output_dir, file_name)
    plt.savefig(output_path, dpi=chart_dpi, bbox_inches="tight")
    print(f"Đã lưu hình: {output_path}")


def detect_price_column(df: pd.DataFrame, candidates: list[str]) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"Không tìm thấy cột giá phù hợp. Các cột hiện có: {df.columns.tolist()}"
    )



def normalize_column_name(col) -> str:
    """
    Chuẩn hóa tên cột Excel:
    - bỏ xuống dòng trong header
    - bỏ khoảng trắng thừa đầu/cuối
    - gom nhiều khoảng trắng thành một khoảng trắng
    """
    return " ".join(str(col).replace("\n", " ").replace("\r", " ").split()).strip()


def read_excel_required_columns(file_path, sheet_name, required_cols):
    """
    Đọc Excel theo các cột cần thiết nhưng không bị lỗi khi header có dấu cách/xuống dòng.
    Ví dụ file có 'GICS Sector\n' vẫn được nhận diện là 'GICS Sector'.
    """
    header = pd.read_excel(file_path, sheet_name=sheet_name, nrows=0, engine="openpyxl")

    original_cols = list(header.columns)
    normalized_to_original = {}

    for col in original_cols:
        normalized = normalize_column_name(col)
        if normalized and not normalized.startswith("Unnamed"):
            normalized_to_original[normalized] = col

    missing_cols = [col for col in required_cols if col not in normalized_to_original]

    if missing_cols:
        print("\nCác cột thực tế trong sheet", sheet_name, ":")
        print([normalize_column_name(c) for c in original_cols])
        raise ValueError(f"Thiếu các cột bắt buộc trong sheet {sheet_name}: {missing_cols}")

    usecols_real = [normalized_to_original[col] for col in required_cols]

    df = pd.read_excel(
        file_path,
        sheet_name=sheet_name,
        usecols=usecols_real,
        engine="openpyxl"
    )

    df.columns = [normalize_column_name(c) for c in df.columns]
    return df

def clean_main_input(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    required_cols = ["Date", "Adjusted Close Price", "Ticker", "GICS Sector"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Thiếu các cột bắt buộc trong sheet chính: {missing_cols}")

    df = df[required_cols].copy()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
    df["Adjusted Close Price"] = pd.to_numeric(df["Adjusted Close Price"], errors="coerce")
    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
    df["GICS Sector"] = df["GICS Sector"].astype(str).str.strip()

    df = df.dropna(subset=["Date", "Adjusted Close Price", "Ticker", "GICS Sector"])

    df = df[
        (df["Ticker"] != "") &
        (df["Ticker"].str.lower() != "nan") &
        (df["Ticker"].str.lower() != "none") &
        (df["GICS Sector"] != "") &
        (df["GICS Sector"].str.lower() != "nan") &
        (df["GICS Sector"].str.lower() != "none")
    ].copy()

    df = df.sort_values(["Date", "Ticker"]).reset_index(drop=True)
    return df


def clean_benchmark_input(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    df = df.copy()
    df.columns = df.columns.str.strip()

    if "Date" not in df.columns:
        raise ValueError("Sheet benchmark phải có cột 'Date'.")

    price_col = detect_price_column(df, ["Close", "Price", "Adjusted Close Price"])

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)

    df[price_col] = (
        df[price_col]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")

    df = df.dropna(subset=["Date", price_col]).copy()
    df = df.sort_values("Date").reset_index(drop=True)

    return df, price_col


def clean_risk_free_input(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    required_cols = ["Date", "Last"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Thiếu các cột bắt buộc trong sheet Risk free rate: {missing_cols}")

    df = df[required_cols].copy()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)

    df["Last"] = (
        df["Last"]
        .astype(str)
        .str.replace("%", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["Last"] = pd.to_numeric(df["Last"], errors="coerce")

    df = df.dropna(subset=["Date", "Last"]).copy()
    df = df.sort_values("Date").reset_index(drop=True)

    df["RF"] = df["Last"]

    return df


def apply_momentum_filter(price_train, returns_train, top_n, momentum_months, avg_trading_days):
    """
    Lọc cổ phiếu theo momentum trước khi tối ưu hóa.

    Momentum = giá cuối kỳ / giá đầu kỳ - 1
    trong N tháng gần nhất của giai đoạn train.

    Lưu ý:
    - price_train có tên cột là ticker gốc: AAA, ACB, ...
    - returns_train có tên cột dạng: AAA_return, ACB_return, ...
    """
    if returns_train.empty:
        raise ValueError("returns_train đang rỗng, không thể áp dụng Momentum Filter.")

    available_tickers = [
        col.replace("_return", "")
        for col in returns_train.columns
    ]

    price_train_for_momentum = price_train.reindex(columns=available_tickers).copy()
    price_train_for_momentum = price_train_for_momentum.dropna(axis=1, how="any")

    if price_train_for_momentum.empty:
        raise ValueError("Không có dữ liệu giá hợp lệ để tính momentum.")

    lookback_days = int((momentum_months / 12) * avg_trading_days)

    if lookback_days < 2:
        raise ValueError("lookback_days quá nhỏ. Hãy tăng momentum_months.")

    if len(price_train_for_momentum) < lookback_days + 1:
        raise ValueError(
            "Dữ liệu train không đủ dài để tính momentum. "
            "Hãy giảm momentum_months hoặc kiểm tra lại dữ liệu."
        )

    price_momentum = price_train_for_momentum.tail(lookback_days + 1).copy()

    momentum_return = (
        price_momentum.iloc[-1] / price_momentum.iloc[0] - 1
    )

    momentum_return = momentum_return.replace([np.inf, -np.inf], np.nan).dropna()

    if momentum_return.empty:
        raise ValueError("Không tính được momentum_return hợp lệ.")

    actual_top_n = min(top_n, len(momentum_return))

    selected_tickers = (
        momentum_return
        .sort_values(ascending=False)
        .head(actual_top_n)
        .index
        .tolist()
    )

    selected_return_cols = [f"{ticker}_return" for ticker in selected_tickers]
    selected_return_cols = [col for col in selected_return_cols if col in returns_train.columns]

    returns_train_filtered = returns_train[selected_return_cols].copy()

    momentum_summary = pd.DataFrame({
        "Ticker": selected_tickers,
        f"Momentum Return {momentum_months}M": momentum_return.reindex(selected_tickers).values,
        "Rank": range(1, len(selected_tickers) + 1)
    })

    momentum_summary = momentum_summary.sort_values(
        by=f"Momentum Return {momentum_months}M",
        ascending=False
    ).reset_index(drop=True)

    return returns_train_filtered, selected_tickers, momentum_summary


def apply_momentum_sma200_filter(
    price_train,
    returns_train,
    top_n,
    momentum_months,
    avg_trading_days,
    sma_window=200,
    require_positive_momentum=True
):
    """
    Phiên bản B: Momentum + SMA200.

    Logic lựa chọn cổ phiếu:
    1) Tính momentum N tháng gần nhất trên giá đóng cửa điều chỉnh.
    2) Tính SMA200 tại ngày cuối cùng của giai đoạn train.
    3) Giữ cổ phiếu có:
       - Giá cuối kỳ train > SMA200
       - Momentum > 0 nếu require_positive_momentum = True
    4) Trong nhóm đạt điều kiện, chọn top_n cổ phiếu có momentum cao nhất.

    Hàm này không dùng dữ liệu test, nên tránh look-ahead bias.
    """
    if returns_train.empty:
        raise ValueError("returns_train đang rỗng, không thể áp dụng Momentum + SMA200 Filter.")

    available_tickers = [
        col.replace("_return", "")
        for col in returns_train.columns
    ]

    price_filter = price_train.reindex(columns=available_tickers).copy()
    price_filter = price_filter.dropna(axis=1, how="any")

    if price_filter.empty:
        raise ValueError("Không có dữ liệu giá hợp lệ để tính Momentum + SMA200.")

    lookback_days = int((momentum_months / 12) * avg_trading_days)

    if lookback_days < 2:
        raise ValueError("lookback_days quá nhỏ. Hãy tăng momentum_months.")

    min_required_days = max(lookback_days + 1, sma_window)
    if len(price_filter) < min_required_days:
        raise ValueError(
            "Dữ liệu train không đủ dài để tính Momentum + SMA200. "
            f"Cần tối thiểu {min_required_days} phiên, hiện có {len(price_filter)} phiên."
        )

    # Momentum N tháng gần nhất
    price_momentum = price_filter.tail(lookback_days + 1).copy()
    momentum_return = price_momentum.iloc[-1] / price_momentum.iloc[0] - 1

    # SMA200 tại ngày cuối kỳ train
    sma200_last = price_filter.rolling(window=sma_window, min_periods=sma_window).mean().iloc[-1]
    last_price = price_filter.iloc[-1]

    filter_summary = pd.DataFrame({
        "Ticker": price_filter.columns,
        "Last Adjusted Close": last_price.reindex(price_filter.columns).values,
        f"SMA{sma_window}": sma200_last.reindex(price_filter.columns).values,
        f"Momentum Return {momentum_months}M": momentum_return.reindex(price_filter.columns).values,
    })

    filter_summary["Above SMA200"] = (
        filter_summary["Last Adjusted Close"] > filter_summary[f"SMA{sma_window}"]
    )

    if require_positive_momentum:
        filter_summary["Positive Momentum"] = (
            filter_summary[f"Momentum Return {momentum_months}M"] > 0
        )
    else:
        filter_summary["Positive Momentum"] = True

    filter_summary = filter_summary.replace([np.inf, -np.inf], np.nan)
    filter_summary = filter_summary.dropna(
        subset=["Last Adjusted Close", f"SMA{sma_window}", f"Momentum Return {momentum_months}M"]
    ).copy()

    filter_summary["Eligible"] = (
        filter_summary["Above SMA200"] & filter_summary["Positive Momentum"]
    )

    eligible_summary = (
        filter_summary[filter_summary["Eligible"]]
        .sort_values(f"Momentum Return {momentum_months}M", ascending=False)
        .copy()
    )

    if eligible_summary.empty:
        raise ValueError(
            "Không có cổ phiếu nào thỏa điều kiện Momentum + SMA200. "
            "Có thể tắt require_positive_momentum hoặc kiểm tra lại dữ liệu."
        )

    actual_top_n = min(top_n, len(eligible_summary))
    selected_summary = eligible_summary.head(actual_top_n).copy()
    selected_summary["Rank"] = range(1, len(selected_summary) + 1)

    selected_tickers = selected_summary["Ticker"].tolist()
    selected_return_cols = [f"{ticker}_return" for ticker in selected_tickers]
    selected_return_cols = [col for col in selected_return_cols if col in returns_train.columns]

    returns_train_filtered = returns_train[selected_return_cols].copy()

    filter_summary = filter_summary.sort_values(
        ["Eligible", f"Momentum Return {momentum_months}M"],
        ascending=[False, False]
    ).reset_index(drop=True)

    return returns_train_filtered, selected_tickers, selected_summary, filter_summary


def portfolio_performance(weights, mu_annual, cov_matrix_annual):
    portfolio_return = np.dot(weights, mu_annual)
    portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix_annual, weights)))
    return portfolio_return, portfolio_volatility


def negative_sharpe(weights, mu_annual, cov_matrix_annual, risk_free_rate):
    portfolio_return, portfolio_volatility = portfolio_performance(
        weights, mu_annual, cov_matrix_annual
    )
    if portfolio_volatility <= 0:
        return 1e6
    sharpe = (portfolio_return - risk_free_rate) / portfolio_volatility
    return -sharpe


def portfolio_volatility_objective(weights, cov_matrix_annual):
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix_annual, weights)))


def build_sector_constraints(asset_names, asset_sector_map, sector_caps, strict=True):
    """
    Tạo danh sách constraint cho scipy.optimize:
    mỗi sector có constraint:
    sector_cap - sum(weights of that sector) >= 0
    """
    sector_to_indices = {}

    for i, ticker in enumerate(asset_names):
        sector = asset_sector_map.get(ticker, None)

        if sector is None or pd.isna(sector) or str(sector).strip() == "":
            raise ValueError(f"Ticker {ticker} không có GICS Sector.")

        sector_to_indices.setdefault(sector, []).append(i)

    if strict:
        missing_caps = sorted(set(sector_to_indices.keys()) - set(sector_caps.keys()))
        if missing_caps:
            raise ValueError(
                f"Các sector sau có trong universe nhưng không có sector cap: {missing_caps}"
            )

    constraints = []

    # Constraint tổng weight = 1
    constraints.append({
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1.0
    })

    # Constraint sector cap
    for sector, indices in sector_to_indices.items():
        if sector not in sector_caps:
            continue

        cap = sector_caps[sector]

        constraints.append({
            "type": "ineq",
            "fun": lambda w, idx=indices, cap=cap: cap - np.sum(w[idx])
        })

    return constraints, sector_to_indices


def try_multiple_starts(mu_annual, cov_matrix_annual, bounds, constraints, risk_free_rate, n_assets):
    """
    Chạy optimizer Max Sharpe với nhiều điểm xuất phát để tăng độ ổn định.
    """
    candidate_starts = []

    # 1) Equal weight
    candidate_starts.append(np.repeat(1.0 / n_assets, n_assets))

    # 2) Random feasible-ish starts
    rng = np.random.default_rng(random_seed)
    for _ in range(20):
        w = rng.random(n_assets)
        w = w / w.sum()
        w = np.minimum(w, max_weight_per_stock)
        if w.sum() == 0:
            continue
        w = w / w.sum()
        candidate_starts.append(w)

    best_result = None
    best_fun = np.inf

    for x0 in candidate_starts:
        result = minimize(
            fun=negative_sharpe,
            x0=x0,
            args=(mu_annual, cov_matrix_annual, risk_free_rate),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 2000, "ftol": 1e-12, "disp": False}
        )

        if result.success and result.fun < best_fun:
            best_fun = result.fun
            best_result = result

    return best_result


def try_multiple_starts_min_vol(cov_matrix_annual, bounds, constraints, n_assets):
    """
    Chạy optimizer Minimum Volatility với nhiều điểm xuất phát.
    """
    candidate_starts = []

    # Equal weight
    candidate_starts.append(np.repeat(1.0 / n_assets, n_assets))

    # Random starts
    rng = np.random.default_rng(random_seed + 999)
    for _ in range(20):
        w = rng.random(n_assets)
        w = w / w.sum()
        w = np.minimum(w, max_weight_per_stock)
        if w.sum() == 0:
            continue
        w = w / w.sum()
        candidate_starts.append(w)

    best_result = None
    best_fun = np.inf

    for x0 in candidate_starts:
        result = minimize(
            fun=portfolio_volatility_objective,
            x0=x0,
            args=(cov_matrix_annual,),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 2000, "ftol": 1e-12, "disp": False}
        )

        if result.success and result.fun < best_fun:
            best_fun = result.fun
            best_result = result

    return best_result


def optimize_selected_portfolio_with_min_weight(
    initial_weights,
    asset_names,
    asset_sector_map,
    sector_caps,
    mu_annual,
    cov_matrix_annual,
    risk_free_rate,
    min_selected_weight,
    max_weight_per_stock
):
    """
    Tối ưu lại danh mục theo logic:
    - Chạy tối ưu lần 1 trên toàn bộ universe.
    - Chọn các mã có weight >= min_selected_weight.
    - Tối ưu lần 2 chỉ trên nhóm mã được chọn.

    Kết quả cuối cùng:
    - Mã không được chọn có weight = 0.
    - Mã được chọn có weight nằm trong [min_selected_weight, max_weight_per_stock].
    - Vẫn giữ constraint tổng weight = 1 và sector cap.
    """
    initial_weights = np.asarray(initial_weights, dtype=float)
    all_asset_names = list(asset_names)

    selected_mask = initial_weights >= min_selected_weight
    selected_indices = np.where(selected_mask)[0]

    if len(selected_indices) == 0:
        raise ValueError(
            f"Không có mã nào đạt tỷ trọng tối thiểu {min_selected_weight:.2%} "
            "sau vòng tối ưu đầu tiên. Hãy giảm min_selected_weight hoặc nới constraint."
        )

    selected_assets = [all_asset_names[i] for i in selected_indices]
    n_selected = len(selected_assets)

    if n_selected * min_selected_weight > 1.0 + 1e-12:
        raise ValueError(
            f"Danh mục không khả thi: {n_selected} mã × {min_selected_weight:.2%} > 100%. "
            "Hãy giảm số mã được chọn hoặc giảm min_selected_weight."
        )

    if n_selected * max_weight_per_stock < 1.0 - 1e-12:
        raise ValueError(
            f"Danh mục không khả thi: {n_selected} mã × {max_weight_per_stock:.2%} < 100%. "
            "Hãy tăng số mã được chọn hoặc tăng max_weight_per_stock."
        )

    mu_selected = mu_annual[selected_indices]
    cov_selected = cov_matrix_annual[np.ix_(selected_indices, selected_indices)]

    selected_bounds = tuple(
        (min_selected_weight, max_weight_per_stock)
        for _ in range(n_selected)
    )

    selected_constraints, selected_sector_to_indices = build_sector_constraints(
        asset_names=selected_assets,
        asset_sector_map=asset_sector_map,
        sector_caps=sector_caps,
        strict=strict_sector_cap
    )

    # Điểm bắt đầu: lấy weights vòng 1 của nhóm được chọn rồi chuẩn hóa lại.
    x0 = initial_weights[selected_indices]
    x0 = x0 / x0.sum()

    # Nếu x0 bị thấp hơn min hoặc cao hơn max thì dùng equal weight làm điểm bắt đầu.
    if (
        np.any(x0 < min_selected_weight - 1e-12)
        or np.any(x0 > max_weight_per_stock + 1e-12)
    ):
        x0 = np.repeat(1.0 / n_selected, n_selected)

    result = minimize(
        fun=negative_sharpe,
        x0=x0,
        args=(mu_selected, cov_selected, risk_free_rate),
        method="SLSQP",
        bounds=selected_bounds,
        constraints=selected_constraints,
        options={"maxiter": 2000, "ftol": 1e-12, "disp": False}
    )

    if not result.success:
        raise ValueError(
            "Optimizer lần 2 không tìm được nghiệm sau khi áp minimum selected weight. "
            f"Message: {result.message}. Hãy giảm min_selected_weight hoặc nới sector_buffer."
        )

    selected_weights = result.x
    selected_weights = np.where(selected_weights < 1e-10, 0.0, selected_weights)
    selected_weights = selected_weights / selected_weights.sum()

    final_weights = np.zeros(len(all_asset_names))
    final_weights[selected_indices] = selected_weights

    selected_return, selected_vol = portfolio_performance(
        selected_weights, mu_selected, cov_selected
    )
    selected_sharpe = (
        (selected_return - risk_free_rate) / selected_vol
        if selected_vol > 0 else np.nan
    )

    selected_info = {
        "Selected Assets": selected_assets,
        "Selected Indices": selected_indices,
        "Selected Count": n_selected,
        "Selected Sector Count": len(selected_sector_to_indices),
        "Initial Selected Weight Sum": initial_weights[selected_indices].sum(),
        "Result Success": result.success,
        "Result Message": result.message,
        "Expected Annual Return": selected_return,
        "Annual Volatility": selected_vol,
        "Sharpe Ratio": selected_sharpe,
    }

    return final_weights, selected_info

def is_feasible_weights(w, asset_names, asset_sector_map, sector_caps, tol=1e-8):
    w = np.asarray(w, dtype=float)

    if np.any(w < -tol):
        return False
    if np.any(w > max_weight_per_stock + tol):
        return False
    if not np.isclose(np.sum(w), 1.0, atol=tol):
        return False

    sector_sum = {}
    for ticker, weight in zip(asset_names, w):
        sector = asset_sector_map[ticker]
        sector_sum[sector] = sector_sum.get(sector, 0.0) + float(weight)

    for sector, total_weight in sector_sum.items():
        if sector not in sector_caps:
            if strict_sector_cap:
                return False
            continue
        if total_weight > sector_caps[sector] + tol:
            return False

    return True


def project_to_simplex_with_cap(v, cap, max_iter=500, tol=1e-10):
    """
    Project vector v về miền:
    - 0 <= w_i <= cap
    - sum(w) = 1

    Lưu ý:
    - Chỉ khả thi nếu len(v) * cap >= 1
    """
    v = np.asarray(v, dtype=float).copy()
    n = len(v)

    if n * cap < 1.0 - tol:
        return None

    w = np.clip(v, 0.0, cap)

    for _ in range(max_iter):
        s = w.sum()
        diff = 1.0 - s

        if abs(diff) <= tol:
            return w

        if diff > 0:
            # cần bơm thêm vào các asset còn room
            room = cap - w
            free = room > tol
            if not np.any(free):
                break

            total_room = room[free].sum()
            if total_room <= tol:
                break

            add = np.zeros_like(w)
            add[free] = diff * room[free] / total_room
            w = np.clip(w + add, 0.0, cap)

        else:
            # cần bớt đi từ các asset đang > 0
            removable = w.copy()
            free = removable > tol
            if not np.any(free):
                break

            total_removable = removable[free].sum()
            if total_removable <= tol:
                break

            sub = np.zeros_like(w)
            sub[free] = (-diff) * removable[free] / total_removable
            w = np.clip(w - sub, 0.0, cap)

    if np.isclose(w.sum(), 1.0, atol=1e-8):
        return w

    return None


def repair_weights_for_sector_caps(w, asset_names, asset_sector_map, sector_caps, max_iter=500, tol=1e-10):
    """
    Sửa weights để thỏa sector cap:
    - giảm tỷ trọng ở sector vượt cap
    - phân bổ phần dư sang các asset còn room
    """
    w = np.asarray(w, dtype=float).copy()
    n = len(w)

    if n == 0:
        return None

    for _ in range(max_iter):
        changed = False

        # 1) ép lại theo cap từng cổ phiếu + tổng = 1
        w = project_to_simplex_with_cap(w, max_weight_per_stock)
        if w is None:
            return None

        # 2) tính tổng sector
        sector_to_indices = {}
        sector_sum = {}

        for i, ticker in enumerate(asset_names):
            sector = asset_sector_map[ticker]
            sector_to_indices.setdefault(sector, []).append(i)
            sector_sum[sector] = sector_sum.get(sector, 0.0) + w[i]

        # 3) giảm sector nào vượt cap
        total_excess = 0.0
        for sector, total in sector_sum.items():
            if sector not in sector_caps:
                if strict_sector_cap:
                    return None
                continue

            cap = sector_caps[sector]
            if total > cap + tol:
                excess = total - cap
                idx = sector_to_indices[sector]

                sector_weights = w[idx]
                sector_total = sector_weights.sum()
                if sector_total <= tol:
                    continue

                reduction = excess * (sector_weights / sector_total)
                w[idx] = np.maximum(0.0, w[idx] - reduction)
                total_excess += excess
                changed = True

        # 4) nếu có phần dư thì phân bổ lại vào asset còn room và sector còn room
        if total_excess > tol:
            room = np.zeros_like(w)

            current_sector_sum = {}
            for i, ticker in enumerate(asset_names):
                sector = asset_sector_map[ticker]
                current_sector_sum[sector] = current_sector_sum.get(sector, 0.0) + w[i]

            for i, ticker in enumerate(asset_names):
                sector = asset_sector_map[ticker]

                stock_room = max_weight_per_stock - w[i]
                if stock_room <= tol:
                    continue

                if sector in sector_caps:
                    sector_room = sector_caps[sector] - current_sector_sum.get(sector, 0.0)
                    room[i] = max(0.0, min(stock_room, sector_room))
                else:
                    if strict_sector_cap:
                        return None
                    room[i] = max(0.0, stock_room)

            total_room = room.sum()
            if total_room > tol:
                w = w + total_excess * room / total_room
                changed = True

        # 5) chuẩn hóa lại
        w = project_to_simplex_with_cap(w, max_weight_per_stock)
        if w is None:
            return None

        if is_feasible_weights(w, asset_names, asset_sector_map, sector_caps):
            return w

        if not changed:
            break

    if is_feasible_weights(w, asset_names, asset_sector_map, sector_caps):
        return w

    return None

def generate_feasible_portfolios(
    n_samples,
    n_assets,
    mu_annual,
    cov_matrix_annual,
    asset_names,
    asset_sector_map,
    sector_caps,
    risk_free_rate,
    seed_weights_list=None
):
    """
    Sinh feasible portfolios ổn định hơn:
    - bắt đầu từ các seed đã khả thi
    - thêm nhiễu nhỏ
    - repair lại theo max_weight và sector cap
    """
    rng = np.random.default_rng(random_seed + 2026)

    records = []
    weights_list = []

    if seed_weights_list is None:
        seed_weights_list = []

    valid_seeds = []
    for w in seed_weights_list:
        if w is None:
            continue
        w = np.asarray(w, dtype=float)
        if len(w) != n_assets:
            continue

        repaired = repair_weights_for_sector_caps(
            w, asset_names, asset_sector_map, sector_caps
        )
        if repaired is not None and is_feasible_weights(
            repaired, asset_names, asset_sector_map, sector_caps
        ):
            valid_seeds.append(repaired)

    # fallback 1: equal weight
    if len(valid_seeds) == 0:
        w0 = np.repeat(1.0 / n_assets, n_assets)
        repaired = repair_weights_for_sector_caps(
            w0, asset_names, asset_sector_map, sector_caps
        )
        if repaired is not None:
            valid_seeds.append(repaired)

    # fallback 2: nhiều random starts rồi repair
    if len(valid_seeds) == 0:
        for _ in range(300):
            w0 = rng.random(n_assets)
            w0 = w0 / w0.sum()
            repaired = repair_weights_for_sector_caps(
                w0, asset_names, asset_sector_map, sector_caps
            )
            if repaired is not None:
                valid_seeds.append(repaired)
                break

    if len(valid_seeds) == 0:
        return pd.DataFrame(columns=["Expected Annual Return", "Annual Volatility", "Sharpe"]), []

    # thêm seed trước
    for w in valid_seeds:
        port_return, port_vol = portfolio_performance(w, mu_annual, cov_matrix_annual)
        sharpe = (port_return - risk_free_rate) / port_vol if port_vol > 0 else np.nan

        records.append({
            "Expected Annual Return": port_return,
            "Annual Volatility": port_vol,
            "Sharpe": sharpe
        })
        weights_list.append(w.copy())

    # sinh thêm quanh seed
    max_attempts = n_samples * 200
    attempts = 0

    while len(records) < n_samples and attempts < max_attempts:
        attempts += 1

        base = valid_seeds[rng.integers(0, len(valid_seeds))]
        noise = rng.normal(loc=0.0, scale=0.015, size=n_assets)

        candidate = base + noise
        candidate = repair_weights_for_sector_caps(
            candidate, asset_names, asset_sector_map, sector_caps
        )

        if candidate is None:
            continue

        if not is_feasible_weights(candidate, asset_names, asset_sector_map, sector_caps):
            continue

        port_return, port_vol = portfolio_performance(candidate, mu_annual, cov_matrix_annual)
        sharpe = (port_return - risk_free_rate) / port_vol if port_vol > 0 else np.nan

        records.append({
            "Expected Annual Return": port_return,
            "Annual Volatility": port_vol,
            "Sharpe": sharpe
        })
        weights_list.append(candidate.copy())

    feasible_df = pd.DataFrame(records)

    if not feasible_df.empty:
        feasible_df = feasible_df.drop_duplicates(
            subset=["Expected Annual Return", "Annual Volatility", "Sharpe"]
        ).reset_index(drop=True)

    return feasible_df, weights_list


def build_efficient_frontier_from_scatter(feasible_df, n_bins=30):
    """
    Xấp xỉ efficient frontier từ scatter feasible portfolios:
    chia volatility thành bins, mỗi bin lấy portfolio có return cao nhất.

    Bản này xử lý an toàn:
    - bỏ NaN / inf
    - bỏ bin rỗng
    - không dùng idxmax trên group rỗng
    """
    df = feasible_df.copy()

    required_cols = ["Annual Volatility", "Expected Annual Return"]
    for col in required_cols:
        if col not in df.columns:
            return pd.DataFrame(columns=required_cols)

    # Ép numeric để tránh lỗi kiểu dữ liệu
    df["Annual Volatility"] = pd.to_numeric(df["Annual Volatility"], errors="coerce")
    df["Expected Annual Return"] = pd.to_numeric(df["Expected Annual Return"], errors="coerce")

    # Loại NaN / inf
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["Annual Volatility", "Expected Annual Return"]).copy()

    if df.empty:
        return pd.DataFrame(columns=required_cols)

    vol_min = df["Annual Volatility"].min()
    vol_max = df["Annual Volatility"].max()

    if pd.isna(vol_min) or pd.isna(vol_max):
        return pd.DataFrame(columns=required_cols)

    # Nếu tất cả volatility gần như giống nhau
    if np.isclose(vol_min, vol_max):
        frontier_df = (
            df[["Annual Volatility", "Expected Annual Return"]]
            .drop_duplicates()
            .sort_values(["Annual Volatility", "Expected Annual Return"])
            .reset_index(drop=True)
        )
        return frontier_df

    # Tạo bin
    bins = np.linspace(vol_min, vol_max, n_bins + 1)
    df["vol_bin"] = pd.cut(df["Annual Volatility"], bins=bins, include_lowest=True)

    # Bỏ các dòng không vào bin nào
    df = df.dropna(subset=["vol_bin"]).copy()

    if df.empty:
        return pd.DataFrame(columns=required_cols)

    # Chỉ group trên các bin có dữ liệu thực sự
    frontier_rows = []

    for _, grp in df.groupby("vol_bin", observed=True):
        if grp.empty:
            continue

        grp = grp.dropna(subset=["Expected Annual Return", "Annual Volatility"])
        if grp.empty:
            continue

        # lấy dòng có return lớn nhất trong bin
        best_idx = grp["Expected Annual Return"].values.argmax()
        best_row = grp.iloc[best_idx]
        frontier_rows.append(best_row)

    if len(frontier_rows) == 0:
        return pd.DataFrame(columns=required_cols)

    frontier = pd.DataFrame(frontier_rows)
    frontier = frontier.sort_values("Annual Volatility").reset_index(drop=True)

    # Giữ phần biên trên
    filtered_rows = []
    best_return_so_far = -np.inf

    for _, row in frontier.iterrows():
        ret = row["Expected Annual Return"]
        if pd.notna(ret) and ret > best_return_so_far + 1e-12:
            filtered_rows.append(row)
            best_return_so_far = ret

    if len(filtered_rows) == 0:
        return pd.DataFrame(columns=required_cols)

    frontier_df = (
        pd.DataFrame(filtered_rows)[["Annual Volatility", "Expected Annual Return"]]
        .drop_duplicates()
        .sort_values("Annual Volatility")
        .reset_index(drop=True)
    )

    return frontier_df




# =========================================================
# HÀM CHẠY MỘT KỲ TỐI ƯU - DÙNG CHO SEMI-ANNUAL REBALANCE
# =========================================================
def calculate_holding_returns(price_table, asset_names, weights, hold_start, hold_end, name):
    """
    Tính lợi suất thực tế trong kỳ nắm giữ.
    Dùng giá trước ngày hold_start để tính được return của ngày giao dịch đầu kỳ.
    """
    hold_start_ts = pd.Timestamp(hold_start)
    hold_end_ts = pd.Timestamp(hold_end)

    price_for_returns = price_table.loc[:hold_end_ts].reindex(columns=asset_names).ffill().copy()
    returns_for_hold = price_for_returns.pct_change()
    returns_for_hold = returns_for_hold.replace([np.inf, -np.inf], np.nan)
    returns_for_hold = returns_for_hold.loc[
        (returns_for_hold.index >= hold_start_ts) &
        (returns_for_hold.index <= hold_end_ts)
    ].copy()
    returns_for_hold = returns_for_hold.dropna(subset=asset_names)

    if returns_for_hold.empty:
        raise ValueError(f"Không có dữ liệu sạch để backtest giai đoạn {hold_start} -> {hold_end}.")

    period_returns = returns_for_hold[asset_names].values @ weights
    return pd.Series(period_returns, index=returns_for_hold.index, name=name)


def run_optimization_period(
    period_label,
    train_start_date,
    train_end_date,
    hold_start_date,
    hold_end_date,
    price_table,
    ticker_sector_map,
    rf_df,
    benchmark_train_returns=None,
    chart_suffix=""
):
    """
    Chạy toàn bộ workflow cho một kỳ tối ưu:
    - Lọc ticker đủ dữ liệu trong train
    - Momentum 6M + SMA200
    - Tối ưu Max Sharpe với ràng buộc long-only, sum weight = 100%, max stock weight, sector cap
    - Tính Min Vol, Equal-weight, feasible portfolios, efficient frontier
    - Monte Carlo 6 tháng
    - Backtest giai đoạn hold tương ứng
    """
    print_title(f"{period_label} - CHẠY MÔ HÌNH TỐI ƯU")

    # =========================================================
    # 1. TÁCH PRICE TRAIN / HOLD
    # =========================================================
    price_train_raw = price_table.loc[train_start_date:train_end_date].copy()
    price_hold_raw = price_table.loc[hold_start_date:hold_end_date].copy()

    if price_train_raw.empty:
        raise ValueError(f"price_train của {period_label} đang rỗng.")
    if price_hold_raw.empty:
        raise ValueError(f"price_hold của {period_label} đang rỗng.")

    print(f"Train period: {train_start_date} -> {train_end_date}")
    print(f"Hold period : {hold_start_date} -> {hold_end_date}")
    print("PRICE TRAIN shape:", price_train_raw.shape)
    print("PRICE HOLD shape :", price_hold_raw.shape)

    # =========================================================
    # 2. LỌC TICKER HỢP LỆ DỰA TRÊN TRAIN
    # =========================================================
    min_obs_train = int(len(price_train_raw) * min_obs_ratio)
    valid_tickers = price_train_raw.columns[
        price_train_raw.notna().sum() >= min_obs_train
    ].tolist()

    if len(valid_tickers) == 0:
        raise ValueError(f"{period_label}: Không có ticker nào đạt tiêu chí dữ liệu tối thiểu trong train.")

    price_train = price_train_raw[valid_tickers].copy().ffill()
    price_hold = price_hold_raw.reindex(columns=valid_tickers).copy().ffill()

    zero_count_train = (price_train == 0).sum()
    zero_tickers = zero_count_train[zero_count_train > 0].index.tolist()
    if len(zero_tickers) > 0:
        print(f"{period_label}: Loại mã có giá = 0 trong train:", zero_tickers)
        price_train = price_train.drop(columns=zero_tickers, errors="ignore")
        price_hold = price_hold.drop(columns=zero_tickers, errors="ignore")

    if price_train.shape[1] == 0:
        raise ValueError(f"{period_label}: Không còn ticker hợp lệ sau khi loại giá = 0.")

    # =========================================================
    # 3. TÍNH RETURNS TRAIN VÀ KHÓA UNIVERSE
    # =========================================================
    returns_train_raw = price_train.pct_change()
    returns_train_raw = returns_train_raw.replace([np.inf, -np.inf], np.nan)
    returns_train_raw = returns_train_raw.iloc[1:].copy()

    bad_cols_train = returns_train_raw.columns[returns_train_raw.isna().any()].tolist()
    if len(bad_cols_train) > 0:
        print(f"{period_label}: Loại cột return train có NaN:", bad_cols_train)

    returns_train_raw = returns_train_raw.drop(columns=bad_cols_train, errors="ignore")
    train_universe_pre_filter = returns_train_raw.columns.tolist()

    if len(train_universe_pre_filter) == 0:
        raise ValueError(f"{period_label}: Không còn tài sản hợp lệ trong train universe.")

    price_train = price_train.reindex(columns=train_universe_pre_filter)
    price_hold = price_hold.reindex(columns=train_universe_pre_filter)

    returns_train = returns_train_raw.copy()
    returns_train.columns = [f"{c}_return" for c in returns_train.columns]

    # =========================================================
    # 4. TÍNH SỐ NGÀY GIAO DỊCH TRUNG BÌNH
    # =========================================================
    trading_days_each_year = returns_train.groupby(returns_train.index.year).size()
    avg_trading_days = trading_days_each_year.mean()

    print(f"{period_label}: Số ngày giao dịch từng năm:")
    print(trading_days_each_year)
    print(f"{period_label}: Số ngày giao dịch trung bình = {avg_trading_days:.2f}")

    # =========================================================
    # 5. MOMENTUM 6M + SMA200 FILTER
    # =========================================================
    sma200_filter_summary = pd.DataFrame()

    if use_momentum_filter and use_sma200_filter:
        (
            returns_train,
            momentum_selected_tickers,
            momentum_summary,
            sma200_filter_summary
        ) = apply_momentum_sma200_filter(
            price_train=price_train,
            returns_train=returns_train,
            top_n=top_momentum_stocks,
            momentum_months=momentum_months,
            avg_trading_days=avg_trading_days,
            sma_window=sma200_window,
            require_positive_momentum=require_positive_momentum
        )
    elif use_momentum_filter:
        returns_train, momentum_selected_tickers, momentum_summary = apply_momentum_filter(
            price_train=price_train,
            returns_train=returns_train,
            top_n=top_momentum_stocks,
            momentum_months=momentum_months,
            avg_trading_days=avg_trading_days
        )
    else:
        momentum_selected_tickers = [c.replace("_return", "") for c in returns_train.columns]
        momentum_summary = pd.DataFrame()

    train_universe = momentum_selected_tickers
    price_train = price_train.reindex(columns=train_universe)
    price_hold = price_hold.reindex(columns=train_universe)

    print(f"{period_label}: Danh sách cổ phiếu sau Momentum + SMA200 Filter:")
    print(train_universe)
    if not sma200_filter_summary.empty:
        print(f"{period_label}: Số cổ phiếu Eligible =", int(sma200_filter_summary["Eligible"].sum()))

    # =========================================================
    # 6. RISK-FREE RATE
    # =========================================================
    # Dùng risk-free rate tại ngày cuối train/rebalance.
    # Nếu không có đúng ngày train_end_date, lấy ngày gần nhất trước đó.
    rf_train_df = rf_df[
        rf_df["Date"] <= pd.Timestamp(train_end_date)
    ].copy()

    if rf_train_df.empty:
        raise ValueError(f"{period_label}: Không có dữ liệu Risk free rate trước hoặc tại ngày {train_end_date}.")

    rf_train_df = rf_train_df.sort_values("Date").copy()
    risk_free_date = rf_train_df["Date"].iloc[-1]
    risk_free_rate = rf_train_df["RF"].iloc[-1]
    risk_free_rate_daily = risk_free_rate / avg_trading_days

    print(f"{period_label}: Risk-free rate date   = {risk_free_date.date()}")
    print(f"{period_label}: Risk-free rate annual = {risk_free_rate:.4%}")
    print(f"{period_label}: Risk-free rate daily  = {risk_free_rate_daily:.8f}")

    # =========================================================
    # 7. SUMMARY STATS, COVARIANCE, CORRELATION
    # =========================================================
    mean_daily_return = returns_train.mean()
    mean_annual_return = mean_daily_return * avg_trading_days
    daily_volatility = returns_train.std()
    annual_volatility = daily_volatility * np.sqrt(avg_trading_days)

    summary = pd.DataFrame({
        "Mean Daily Return": mean_daily_return,
        "Mean Annual Return": mean_annual_return,
        "Daily Volatility": daily_volatility,
        "Annual Volatility": annual_volatility
    }).reset_index().rename(columns={"index": "Ticker"})
    summary["Ticker"] = summary["Ticker"].str.replace("_return", "", regex=False)

    cov_matrix_daily = returns_train.cov()
    corr_matrix = returns_train.corr()
    corr_matrix.columns = corr_matrix.columns.str.replace("_return", "", regex=False)
    corr_matrix.index = corr_matrix.index.str.replace("_return", "", regex=False)

    mu_daily = returns_train.mean().values
    cov_matrix_daily_np = returns_train.cov().values
    num_assets = len(mu_daily)

    if num_assets == 0:
        raise ValueError(f"{period_label}: Không còn cổ phiếu hợp lệ sau khi làm sạch dữ liệu.")

    cov_matrix_daily_np = cov_matrix_daily_np + np.eye(num_assets) * epsilon
    mu_annual = returns_train.mean().values * avg_trading_days
    cov_matrix_annual = returns_train.cov().values * avg_trading_days
    cov_matrix_annual = cov_matrix_annual + np.eye(num_assets) * epsilon

    # =========================================================
    # 8. MAP TICKER -> SECTOR
    # =========================================================
    asset_names = returns_train.columns.str.replace("_return", "", regex=False).tolist()
    asset_sector_df = (
        ticker_sector_map.drop_duplicates(subset=["Ticker"])
        .set_index("Ticker")
        .reindex(asset_names)
        .reset_index()
    )

    if asset_sector_df["GICS Sector"].isna().any():
        missing_sector_tickers = asset_sector_df.loc[
            asset_sector_df["GICS Sector"].isna(), "Ticker"
        ].tolist()
        raise ValueError(f"{period_label}: Các ticker sau không có GICS Sector: {missing_sector_tickers}")

    asset_sector_map = dict(zip(asset_sector_df["Ticker"], asset_sector_df["GICS Sector"]))

    # =========================================================
    # 9. TỐI ƯU MAX SHARPE - KHÔNG DÙNG MIN SELECTED WEIGHT
    # =========================================================
    bounds = tuple((0.0, max_weight_per_stock) for _ in range(num_assets))
    constraints, sector_to_indices = build_sector_constraints(
        asset_names=asset_names,
        asset_sector_map=asset_sector_map,
        sector_caps=sector_caps,
        strict=strict_sector_cap
    )

    if num_assets * max_weight_per_stock < 1.0 - 1e-12:
        raise ValueError(
            f"{period_label}: Bài toán không khả thi vì num_assets * max_weight_per_stock < 1."
        )

    opt_result = try_multiple_starts(
        mu_annual=mu_annual,
        cov_matrix_annual=cov_matrix_annual,
        bounds=bounds,
        constraints=constraints,
        risk_free_rate=risk_free_rate,
        n_assets=num_assets
    )

    if opt_result is None or not opt_result.success:
        raise ValueError(
            f"{period_label}: Optimizer không tìm được nghiệm thỏa constraint. "
            "Bạn nên tăng sector_buffer hoặc nới max_weight_per_stock."
        )

    optimal_weights = opt_result.x
    optimal_weights = np.where(optimal_weights < 1e-10, 0.0, optimal_weights)
    optimal_weights = optimal_weights / optimal_weights.sum()

    opt_return, opt_vol = portfolio_performance(optimal_weights, mu_annual, cov_matrix_annual)
    opt_sharpe = (opt_return - risk_free_rate) / opt_vol if opt_vol > 0 else np.nan

    print(f"{period_label}: Optimizer success = {opt_result.success}")
    print(f"{period_label}: Expected Annual Return = {opt_return:.6f} ({opt_return:.2%})")
    print(f"{period_label}: Annual Volatility      = {opt_vol:.6f} ({opt_vol:.2%})")
    print(f"{period_label}: Sharpe Ratio           = {opt_sharpe:.6f}")

    # =========================================================
    # 10. MIN VOL VÀ EQUAL-WEIGHT TRONG TRAIN
    # =========================================================
    min_vol_result = try_multiple_starts_min_vol(
        cov_matrix_annual=cov_matrix_annual,
        bounds=bounds,
        constraints=constraints,
        n_assets=num_assets
    )

    if min_vol_result is None or not min_vol_result.success:
        raise ValueError(f"{period_label}: Không tìm được Minimum Volatility Portfolio thỏa constraint.")

    min_vol_weights = min_vol_result.x
    min_vol_weights = np.where(min_vol_weights < 1e-10, 0.0, min_vol_weights)
    min_vol_weights = min_vol_weights / min_vol_weights.sum()

    min_vol_return, min_vol_vol = portfolio_performance(min_vol_weights, mu_annual, cov_matrix_annual)
    min_vol_sharpe = (min_vol_return - risk_free_rate) / min_vol_vol if min_vol_vol > 0 else np.nan

    equal_weights = np.repeat(1.0 / num_assets, num_assets)
    equal_return, equal_vol = portfolio_performance(equal_weights, mu_annual, cov_matrix_annual)
    equal_sharpe = (equal_return - risk_free_rate) / equal_vol if equal_vol > 0 else np.nan

    # =========================================================
    # 11. WEIGHTS VÀ SECTOR WEIGHTS
    # =========================================================
    weights_df = pd.DataFrame({
        "Period": period_label,
        "Ticker": asset_names,
        "Weight": optimal_weights
    })
    weights_df["Selected"] = weights_df["Weight"] > 1e-10
    weights_df = weights_df.merge(
        ticker_sector_map.drop_duplicates(subset=["Ticker"]),
        on="Ticker",
        how="left"
    )
    weights_df = weights_df.sort_values(by="Weight", ascending=False).reset_index(drop=True)

    sector_weight_df = (
        weights_df.groupby("GICS Sector", dropna=False)["Weight"]
        .sum()
        .reset_index()
        .sort_values("Weight", ascending=False)
        .reset_index(drop=True)
    )
    sector_weight_df.insert(0, "Period", period_label)
    sector_weight_df["Benchmark Sector Cap"] = sector_weight_df["GICS Sector"].map(benchmark_sector_caps)
    sector_weight_df["Buffer"] = sector_buffer
    sector_weight_df["Final Sector Cap"] = sector_weight_df["GICS Sector"].map(sector_caps)
    sector_weight_df["Within Cap"] = (
        sector_weight_df["Weight"] <= sector_weight_df["Final Sector Cap"] + 1e-12
    )

    # =========================================================
    # 12. FEASIBLE PORTFOLIOS & EFFICIENT FRONTIER
    # =========================================================
    seed_weights_list = [optimal_weights, min_vol_weights, equal_weights]
    feasible_df, feasible_weights = generate_feasible_portfolios(
        n_samples=num_feasible_samples,
        n_assets=num_assets,
        mu_annual=mu_annual,
        cov_matrix_annual=cov_matrix_annual,
        asset_names=asset_names,
        asset_sector_map=asset_sector_map,
        sector_caps=sector_caps,
        risk_free_rate=risk_free_rate,
        seed_weights_list=seed_weights_list
    )

    if feasible_df.empty:
        feasible_df = pd.DataFrame([
            {"Expected Annual Return": opt_return, "Annual Volatility": opt_vol, "Sharpe": opt_sharpe},
            {"Expected Annual Return": min_vol_return, "Annual Volatility": min_vol_vol, "Sharpe": min_vol_sharpe},
            {"Expected Annual Return": equal_return, "Annual Volatility": equal_vol, "Sharpe": equal_sharpe}
        ])

    feasible_df.insert(0, "Period", period_label)
    frontier_df = build_efficient_frontier_from_scatter(feasible_df.drop(columns=["Period"], errors="ignore"), n_bins=60)
    if not frontier_df.empty:
        frontier_df.insert(0, "Period", period_label)

    # =========================================================
    # 13. MONTE CARLO 6 THÁNG
    # =========================================================
    np.random.seed(random_seed)
    simulation_horizon = int(round(avg_trading_days / 2))

    sim_terminal_returns = []
    sim_terminal_values = []
    sim_annual_vols = []

    for _ in range(num_simulations):
        simulated_asset_returns = np.random.multivariate_normal(
            mean=mu_daily,
            cov=cov_matrix_daily_np,
            size=simulation_horizon
        )
        simulated_portfolio_daily_returns = simulated_asset_returns @ optimal_weights
        terminal_value = np.prod(1 + simulated_portfolio_daily_returns)
        terminal_return = terminal_value - 1
        annual_vol = np.std(simulated_portfolio_daily_returns, ddof=1) * np.sqrt(avg_trading_days)

        sim_terminal_values.append(terminal_value)
        sim_terminal_returns.append(terminal_return)
        sim_annual_vols.append(annual_vol)

    sim_terminal_returns = np.array(sim_terminal_returns)
    sim_terminal_values = np.array(sim_terminal_values)
    sim_annual_vols = np.array(sim_annual_vols)

    output_summary = pd.DataFrame({
        "Period": period_label,
        "Metric": [
            "Mean Terminal Return",
            "Median Terminal Return",
            "Std Dev of Terminal Return",
            "95% CI Lower",
            "95% CI Upper",
            "Probability of Loss",
            f"Probability Return >= {target_return:.0%}",
            "Simulation Horizon Trading Days"
        ],
        "Value": [
            np.mean(sim_terminal_returns),
            np.median(sim_terminal_returns),
            np.std(sim_terminal_returns, ddof=1),
            np.percentile(sim_terminal_returns, 2.5),
            np.percentile(sim_terminal_returns, 97.5),
            np.mean(sim_terminal_returns < 0),
            np.mean(sim_terminal_returns >= target_return),
            simulation_horizon
        ]
    })

    mc_df = pd.DataFrame({
        "Period": period_label,
        "Terminal Return": sim_terminal_returns,
        "Terminal Value": sim_terminal_values,
        "Annual Volatility": sim_annual_vols
    })

    # =========================================================
    # 14. BACKTEST HOLDING PERIOD
    # =========================================================
    portfolio_returns = calculate_holding_returns(
        price_table=price_table,
        asset_names=asset_names,
        weights=optimal_weights,
        hold_start=hold_start_date,
        hold_end=hold_end_date,
        name=f"{period_label} Optimal Portfolio Return"
    )

    equal_weight_returns = calculate_holding_returns(
        price_table=price_table,
        asset_names=asset_names,
        weights=equal_weights,
        hold_start=hold_start_date,
        hold_end=hold_end_date,
        name=f"{period_label} Equal-weight Benchmark Return"
    )

    expected_return_note = (
        "Expected Annual Return là lợi suất kỳ vọng của danh mục tối ưu, "
        f"được ước lượng từ lợi suất trung bình lịch sử trong giai đoạn train {train_start_date} đến {train_end_date}. "
        "Đây không phải là lợi suất chắc chắn đạt được."
    )

    portfolio_summary = pd.DataFrame({
        "Period": period_label,
        "Metric": [
            "Expected Annual Return",
            "Annual Volatility",
            "Sharpe Ratio",
            "Risk-free Rate",
            "Momentum Filter Used",
            "Momentum Lookback Months",
            "Top Momentum Stocks",
            "SMA200 Filter Used",
            "SMA Window",
            "Require Positive Momentum",
            "Eligible Stocks After SMA200 Filter",
            "Number of Assets After Filter",
            "Training Period",
            "Holding Period",
            "Interpretation"
        ],
        "Value": [
            opt_return,
            opt_vol,
            opt_sharpe,
            risk_free_rate,
            use_momentum_filter,
            momentum_months if use_momentum_filter else "N/A",
            top_momentum_stocks if use_momentum_filter else "N/A",
            use_sma200_filter,
            sma200_window if use_sma200_filter else "N/A",
            require_positive_momentum if use_sma200_filter else "N/A",
            int(sma200_filter_summary["Eligible"].sum()) if not sma200_filter_summary.empty else "N/A",
            num_assets,
            f"{train_start_date} to {train_end_date}",
            f"{hold_start_date} to {hold_end_date}",
            expected_return_note
        ]
    })

    portfolio_result = pd.DataFrame({
        "Period": period_label,
        "Metric": ["Return", "Volatility", "Sharpe"],
        "Max Sharpe": [opt_return, opt_vol, opt_sharpe],
        "Min Vol": [min_vol_return, min_vol_vol, min_vol_sharpe],
        "Equal Weight": [equal_return, equal_vol, equal_sharpe]
    })

    result = {
        "period_label": period_label,
        "train_start": train_start_date,
        "train_end": train_end_date,
        "hold_start": hold_start_date,
        "hold_end": hold_end_date,
        "price_train": price_train,
        "price_hold": price_hold,
        "returns_train": returns_train,
        "summary": summary,
        "momentum_summary": momentum_summary,
        "sma200_filter_summary": sma200_filter_summary,
        "cov_matrix_daily": cov_matrix_daily,
        "corr_matrix": corr_matrix,
        "asset_names": asset_names,
        "asset_sector_map": asset_sector_map,
        "optimal_weights": optimal_weights,
        "opt_return": opt_return,
        "opt_vol": opt_vol,
        "opt_sharpe": opt_sharpe,
        "min_vol_weights": min_vol_weights,
        "min_vol_return": min_vol_return,
        "min_vol_vol": min_vol_vol,
        "min_vol_sharpe": min_vol_sharpe,
        "equal_weights": equal_weights,
        "equal_return": equal_return,
        "equal_vol": equal_vol,
        "equal_sharpe": equal_sharpe,
        "risk_free_rate": risk_free_rate,
        "risk_free_rate_daily": risk_free_rate_daily,
        "avg_trading_days": avg_trading_days,
        "weights_df": weights_df,
        "sector_weight_df": sector_weight_df,
        "feasible_df": feasible_df,
        "frontier_df": frontier_df,
        "output_summary": output_summary,
        "mc_df": mc_df,
        "sim_terminal_returns": sim_terminal_returns,
        "portfolio_returns": portfolio_returns,
        "equal_weight_returns": equal_weight_returns,
        "portfolio_summary": portfolio_summary,
        "portfolio_result": portfolio_result,
        "expected_return_note": expected_return_note
    }

    return result


def plot_monte_carlo_charts(period_result, hist_filename, cdf_filename, title_suffix=""):
    sim_terminal_returns = period_result["sim_terminal_returns"]
    output_summary = period_result["output_summary"]

    mean_mc_return = output_summary.loc[output_summary["Metric"] == "Mean Terminal Return", "Value"].iloc[0]
    ci_95_lower = output_summary.loc[output_summary["Metric"] == "95% CI Lower", "Value"].iloc[0]
    ci_95_upper = output_summary.loc[output_summary["Metric"] == "95% CI Upper", "Value"].iloc[0]

    plt.figure(figsize=chart_figsize)
    plt.hist(sim_terminal_returns, bins=50, edgecolor="black", alpha=0.70)
    plt.axvline(mean_mc_return, linestyle="--", linewidth=2, label="Lợi suất trung bình")
    plt.axvline(ci_95_lower, linestyle="--", linewidth=2, label="Cận dưới 95%")
    plt.axvline(ci_95_upper, linestyle="--", linewidth=2, label="Cận trên 95%")
    plt.axvline(target_return, linestyle=":", linewidth=2, label=f"Mục tiêu {target_return:.0%}")
    apply_chart_style(
        title=f"Phân phối lợi suất cuối kỳ {title_suffix}".strip(),
        xlabel="Lợi suất cuối kỳ",
        ylabel="Tần suất"
    )
    save_chart(hist_filename)
    plt.show()

    sorted_returns = np.sort(sim_terminal_returns)
    cumulative_probs = np.arange(1, len(sorted_returns) + 1) / len(sorted_returns)

    plt.figure(figsize=chart_figsize)
    plt.plot(sorted_returns, cumulative_probs, linewidth=2)
    plt.axvline(0, linestyle="--", linewidth=2, label="Ngưỡng hòa vốn 0%")
    plt.axvline(target_return, linestyle=":", linewidth=2, label=f"Mục tiêu {target_return:.0%}")
    apply_chart_style(
        title=f"Xác suất tích lũy lợi suất cuối kỳ {title_suffix}".strip(),
        xlabel="Lợi suất cuối kỳ",
        ylabel="Xác suất tích lũy"
    )
    save_chart(cdf_filename)
    plt.show()


def plot_efficient_frontier(period_result, benchmark_train_return_annual, benchmark_train_vol_annual, filename, title_suffix=""):
    feasible_df = period_result["feasible_df"]
    frontier_df = period_result["frontier_df"]

    plot_feasible_df = feasible_df.drop(columns=["Period"], errors="ignore")
    plot_frontier_df = frontier_df.drop(columns=["Period"], errors="ignore")

    plt.figure(figsize=(11, 7))
    scatter = plt.scatter(
        plot_feasible_df["Annual Volatility"],
        plot_feasible_df["Expected Annual Return"],
        c=plot_feasible_df["Sharpe"],
        cmap="viridis",
        alpha=0.5,
        s=18
    )
    cbar = plt.colorbar(scatter)
    cbar.set_label("Tỷ lệ Sharpe")

    if not plot_frontier_df.empty:
        plt.plot(
            plot_frontier_df["Annual Volatility"],
            plot_frontier_df["Expected Annual Return"],
            linewidth=2.5,
            label="Đường biên hiệu quả xấp xỉ"
        )

    plt.scatter(
        period_result["opt_vol"],
        period_result["opt_return"],
        marker="*",
        s=300,
        label="Danh mục tối đa Sharpe"
    )
    plt.scatter(
        period_result["min_vol_vol"],
        period_result["min_vol_return"],
        marker="X",
        s=220,
        label="Danh mục biến động tối thiểu"
    )
    plt.scatter(
        period_result["equal_vol"],
        period_result["equal_return"],
        marker="D",
        s=130,
        label="Danh mục phân bổ đều"
    )

    if pd.notna(benchmark_train_return_annual) and pd.notna(benchmark_train_vol_annual):
        plt.scatter(
            benchmark_train_vol_annual,
            benchmark_train_return_annual,
            marker="P",
            s=180,
            label="Chỉ số VN100"
        )

    apply_chart_style(
        title=f"Đường biên hiệu quả xấp xỉ {title_suffix}".strip(),
        xlabel="Độ biến động năm",
        ylabel="Lợi suất kỳ vọng năm"
    )
    save_chart(filename)
    plt.show()


def calc_backtest_metrics(return_series, risk_free_rate, avg_trading_days):
    """
    Tính chỉ tiêu backtest từ chuỗi lợi suất ngày.
    """
    return_series = pd.Series(return_series).dropna()
    if return_series.empty:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    cumulative_value = (1 + return_series).cumprod()
    final_cumulative_value = cumulative_value.iloc[-1]
    cumulative_return = final_cumulative_value - 1
    annualized_return = return_series.mean() * avg_trading_days
    annualized_volatility = return_series.std(ddof=1) * np.sqrt(avg_trading_days)
    sharpe_ratio = (
        (annualized_return - risk_free_rate) / annualized_volatility
        if annualized_volatility > 0 else np.nan
    )

    return (
        final_cumulative_value,
        cumulative_return,
        annualized_return,
        annualized_volatility,
        sharpe_ratio
    )


def main():
    # =========================================================
    # BƯỚC 1: ĐỌC VÀ LÀM SẠCH DỮ LIỆU GIÁ
    # =========================================================
    print_title("BƯỚC 1 - ĐỌC VÀ LÀM SẠCH DỮ LIỆU GIÁ")

    df_raw = read_excel_required_columns(
        file_path=file_path,
        sheet_name=main_sheet_name,
        required_cols=["Date", "Adjusted Close Price", "Ticker", "GICS Sector"]
    )
    df = clean_main_input(df_raw)

    ticker_sector_map = (
        df[["Ticker", "GICS Sector"]]
        .drop_duplicates()
        .sort_values(["Ticker", "GICS Sector"])
        .reset_index(drop=True)
    )

    df = df[
        (df["Date"] >= pd.Timestamp(full_start_date)) &
        (df["Date"] <= pd.Timestamp(full_end_date))
    ].copy()

    price_table = df.pivot_table(
        index="Date",
        columns="Ticker",
        values="Adjusted Close Price",
        aggfunc="first"
    ).sort_index()

    print("Dữ liệu sạch:", df.shape)
    print("Price table shape:", price_table.shape)

    # =========================================================
    # BƯỚC 2: ĐỌC VÀ LÀM SẠCH RISK-FREE RATE
    # =========================================================
    print_title("BƯỚC 2 - ĐỌC VÀ LÀM SẠCH RISK-FREE RATE")

    rf_raw = read_excel_required_columns(
        file_path=file_path,
        sheet_name=risk_free_sheet_name,
        required_cols=["Date", "Last"]
    )
    rf_df = clean_risk_free_input(rf_raw)

    print("Risk-free data shape:", rf_df.shape)

    # =========================================================
    # BƯỚC 3: ĐỌC BENCHMARK VN100
    # =========================================================
    print_title("BƯỚC 3 - ĐỌC VÀ LÀM SẠCH BENCHMARK VN100")

    benchmark_raw = pd.read_excel(file_path, sheet_name=benchmark_sheet_name, engine="openpyxl")
    benchmark_raw.columns = [normalize_column_name(c) for c in benchmark_raw.columns]
    benchmark_df, benchmark_price_col = clean_benchmark_input(benchmark_raw)

    print("Benchmark price column:", benchmark_price_col)
    print("Benchmark data shape:", benchmark_df.shape)

    # =========================================================
    # BƯỚC 4: LẦN TỐI ƯU 1 - 31/12/2024
    # =========================================================
    period1 = run_optimization_period(
        period_label="Optimization 1 - 31/12/2024",
        train_start_date="2020-01-01",
        train_end_date="2024-12-31",
        hold_start_date="2025-01-01",
        hold_end_date="2025-06-30",
        price_table=price_table,
        ticker_sector_map=ticker_sector_map,
        rf_df=rf_df,
        chart_suffix="_P1"
    )

    # =========================================================
    # BƯỚC 5: REBALANCE 30/06/2025 - LẦN TỐI ƯU 2
    # =========================================================
    period2 = run_optimization_period(
        period_label="Optimization 2 - Rebalance 30/06/2025",
        train_start_date="2020-01-01",
        train_end_date="2025-06-30",
        hold_start_date="2025-07-01",
        hold_end_date="2025-12-31",
        price_table=price_table,
        ticker_sector_map=ticker_sector_map,
        rf_df=rf_df,
        chart_suffix="_P2"
    )

    # =========================================================
    # BƯỚC 6: BENCHMARK TRAIN POINTS CHO EFFICIENT FRONTIER
    # =========================================================
    def benchmark_train_stats(start_date, end_date, rf_rate, avg_days):
        benchmark_train = benchmark_df[
            (benchmark_df["Date"] >= pd.Timestamp(start_date)) &
            (benchmark_df["Date"] <= pd.Timestamp(end_date))
        ].copy()
        benchmark_train = benchmark_train.set_index("Date")
        if benchmark_train.empty:
            return np.nan, np.nan, np.nan
        benchmark_train_returns = benchmark_train[benchmark_price_col].pct_change().dropna()
        benchmark_train_return_annual = benchmark_train_returns.mean() * avg_days
        benchmark_train_vol_annual = benchmark_train_returns.std() * np.sqrt(avg_days)
        benchmark_train_sharpe = (
            (benchmark_train_return_annual - rf_rate) / benchmark_train_vol_annual
            if benchmark_train_vol_annual > 0 else np.nan
        )
        return benchmark_train_return_annual, benchmark_train_vol_annual, benchmark_train_sharpe

    benchmark_train_return_annual_1, benchmark_train_vol_annual_1, benchmark_train_sharpe_1 = benchmark_train_stats(
        period1["train_start"], period1["train_end"], period1["risk_free_rate"], period1["avg_trading_days"]
    )
    benchmark_train_return_annual_2, benchmark_train_vol_annual_2, benchmark_train_sharpe_2 = benchmark_train_stats(
        period2["train_start"], period2["train_end"], period2["risk_free_rate"], period2["avg_trading_days"]
    )

    # =========================================================
    # BƯỚC 7: VẼ MONTE CARLO VÀ EFFICIENT FRONTIER
    # =========================================================
    print_title("BƯỚC 7 - VẼ MONTE CARLO VÀ EFFICIENT FRONTIER")

    # Giữ tên file hình chính của model cũ cho kỳ tối ưu 1
    plot_monte_carlo_charts(
        period1,
        hist_filename="Hinh_4_2_Phan_phoi_loi_suat_Monte_Carlo.png",
        cdf_filename="Phu_luc_Xac_suat_tich_luy_Monte_Carlo.png",
        title_suffix="- Kỳ 1"
    )
    plot_efficient_frontier(
        period1,
        benchmark_train_return_annual_1,
        benchmark_train_vol_annual_1,
        filename="Hinh_4_1_Duong_bien_hieu_qua_xap_xi.png",
        title_suffix="- Kỳ 1"
    )

    # Bổ sung hình riêng cho kỳ rebalance thứ 2
    plot_monte_carlo_charts(
        period2,
        hist_filename="Hinh_4_2B_Phan_phoi_loi_suat_Monte_Carlo_Rebalance.png",
        cdf_filename="Phu_luc_Xac_suat_tich_luy_Monte_Carlo_Rebalance.png",
        title_suffix="- Kỳ 2 sau rebalance"
    )
    plot_efficient_frontier(
        period2,
        benchmark_train_return_annual_2,
        benchmark_train_vol_annual_2,
        filename="Hinh_4_1B_Duong_bien_hieu_qua_xap_xi_Rebalance.png",
        title_suffix="- Kỳ 2 sau rebalance"
    )

    # =========================================================
    # BƯỚC 8: BACKTEST 2025 - GHÉP 2 KỲ HOLDING
    # =========================================================
    print_title("BƯỚC 8 - BACKTEST 2025 SAU REBALANCE")

    portfolio_returns_2025 = pd.concat([
        period1["portfolio_returns"],
        period2["portfolio_returns"]
    ]).sort_index()
    portfolio_returns_2025.name = "Optimal Portfolio Return"

    equal_weight_benchmark_returns_2025 = pd.concat([
        period1["equal_weight_returns"],
        period2["equal_weight_returns"]
    ]).sort_index()
    equal_weight_benchmark_returns_2025.name = "Equal-weight Benchmark Return"

    cumulative_return = (1 + portfolio_returns_2025).cumprod()
    equal_weight_benchmark_cumulative_return = (1 + equal_weight_benchmark_returns_2025).cumprod()

    # VN100 Benchmark 2025
    benchmark_2025 = benchmark_df[
        (benchmark_df["Date"] >= pd.Timestamp(test_start)) &
        (benchmark_df["Date"] <= pd.Timestamp(test_end))
    ].copy()
    benchmark_2025 = benchmark_2025.set_index("Date")

    if benchmark_2025.empty:
        raise ValueError("Benchmark 2025 đang rỗng. Hãy kiểm tra lại sheet Benchmark VN100.")

    benchmark_returns_2025 = benchmark_2025[benchmark_price_col].pct_change().dropna()
    benchmark_returns_2025.name = "VN100 Benchmark Return"
    benchmark_cumulative_return = (1 + benchmark_returns_2025).cumprod()

    comparison_df = pd.concat(
        [
            cumulative_return.rename("Optimal Portfolio"),
            benchmark_cumulative_return.rename("VN100 Benchmark"),
            equal_weight_benchmark_cumulative_return.rename("Equal-weight Benchmark")
        ],
        axis=1,
        sort=False
    ).dropna()

    if comparison_df.empty:
        raise ValueError("comparison_df đang rỗng. Không có ngày chung giữa danh mục và các benchmark.")

    print(comparison_df.head())
    print(comparison_df.tail())

    # =========================================================
    # BƯỚC 9: BACKTEST METRICS
    # =========================================================
    print_title("BƯỚC 9 - TỔNG HỢP HIỆU QUẢ BACKTEST 2025")

    avg_trading_days_backtest = (period1["avg_trading_days"] + period2["avg_trading_days"]) / 2
    rf_2025_df = rf_df[
        (rf_df["Date"] >= pd.Timestamp(test_start)) &
        (rf_df["Date"] <= pd.Timestamp(test_end))
    ].copy()
    risk_free_rate_backtest = rf_2025_df["RF"].mean() if not rf_2025_df.empty else period2["risk_free_rate"]

    backtest_return_series = {
        "Optimal Portfolio": portfolio_returns_2025,
        "VN100 Benchmark": benchmark_returns_2025,
        "Equal-weight Benchmark": equal_weight_benchmark_returns_2025
    }

    backtest_rows = []
    for portfolio_name, return_series in backtest_return_series.items():
        final_value, cum_ret, ann_ret, ann_vol, sharpe = calc_backtest_metrics(
            return_series,
            risk_free_rate_backtest,
            avg_trading_days_backtest
        )
        backtest_rows.append({
            "Portfolio": portfolio_name,
            "Final Cumulative Value": final_value,
            "Cumulative Return": cum_ret,
            "Annualized Return": ann_ret,
            "Annualized Volatility": ann_vol,
            "Sharpe Ratio": sharpe
        })

    backtest_summary = pd.DataFrame(backtest_rows)
    print(backtest_summary)

    # =========================================================
    # BƯỚC 10: VẼ CHART SO SÁNH HIỆU SUẤT 2025
    # =========================================================
    print_title("BƯỚC 10 - VẼ CHART SO SÁNH HIỆU SUẤT 2025")

    plt.figure(figsize=chart_figsize)
    plt.plot(
        comparison_df.index,
        comparison_df["Optimal Portfolio"],
        label="Danh mục tối ưu",
        linewidth=2
    )
    plt.plot(
        comparison_df.index,
        comparison_df["VN100 Benchmark"],
        label="Chỉ số VN100",
        linewidth=2,
        linestyle="--"
    )
    plt.plot(
        comparison_df.index,
        comparison_df["Equal-weight Benchmark"],
        label="Danh mục phân bổ đều",
        linewidth=2,
        linestyle=":"
    )
    plt.axvline(pd.Timestamp("2025-06-30"), linestyle="--", linewidth=1.5, label="Rebalance 30/06/2025")
    apply_chart_style(
        title="Hiệu quả tích lũy năm 2025",
        xlabel="Thời gian",
        ylabel="Giá trị tích lũy của 1 đồng đầu tư"
    )
    save_chart("Hinh_4_3_Hieu_qua_tich_luy_2025.png")
    plt.show()

    # =========================================================
    # BƯỚC 11: EXPORT KẾT QUẢ RA EXCEL
    # =========================================================
    print_title("BƯỚC 11 - EXPORT KẾT QUẢ RA EXCEL")

    output_file = os.path.join(folder_path, "Portfolio_Output.xlsx")

    # Alias để giữ tên sheet chính giống model cũ: kỳ tối ưu 1 là output chính
    price_train = period1["price_train"]
    price_test = price_table.loc[test_start:test_end].copy()
    returns_train = period1["returns_train"]
    returns_test = price_test.pct_change().replace([np.inf, -np.inf], np.nan).iloc[1:].copy()
    summary = period1["summary"]
    momentum_summary = period1["momentum_summary"]
    sma200_filter_summary = period1["sma200_filter_summary"]
    cov_matrix_daily = period1["cov_matrix_daily"]
    corr_matrix = period1["corr_matrix"]
    weights_df = period1["weights_df"]
    sector_weight_df = period1["sector_weight_df"]
    feasible_df = period1["feasible_df"]
    frontier_df = period1["frontier_df"]
    output_summary = period1["output_summary"]
    mc_df = period1["mc_df"]
    portfolio_result = period1["portfolio_result"]
    portfolio_summary = period1["portfolio_summary"]

    # Các bảng tổng hợp 2 kỳ
    rebalanced_weights_df = pd.concat([period1["weights_df"], period2["weights_df"]], ignore_index=True)
    rebalanced_sector_weight_df = pd.concat([period1["sector_weight_df"], period2["sector_weight_df"]], ignore_index=True)
    rebalanced_portfolio_result = pd.concat([period1["portfolio_result"], period2["portfolio_result"]], ignore_index=True)
    rebalanced_portfolio_summary = pd.concat([period1["portfolio_summary"], period2["portfolio_summary"]], ignore_index=True)
    rebalanced_mc_summary = pd.concat([period1["output_summary"], period2["output_summary"]], ignore_index=True)
    rebalanced_mc_detail = pd.concat([period1["mc_df"], period2["mc_df"]], ignore_index=True)
    rebalanced_feasible = pd.concat([period1["feasible_df"], period2["feasible_df"]], ignore_index=True)
    rebalanced_frontier = pd.concat([period1["frontier_df"], period2["frontier_df"]], ignore_index=True)

    holding_period_returns = pd.concat([
        portfolio_returns_2025,
        equal_weight_benchmark_returns_2025,
        benchmark_returns_2025
    ], axis=1, sort=False)

    rebalance_schedule = pd.DataFrame([
        {
            "Optimization": "Optimization 1",
            "Train Start": period1["train_start"],
            "Train End": period1["train_end"],
            "Hold Start": period1["hold_start"],
            "Hold End": period1["hold_end"],
            "Risk-free Rate": period1["risk_free_rate"],
            "Number of Assets": len(period1["asset_names"]),
            "Expected Annual Return": period1["opt_return"],
            "Annual Volatility": period1["opt_vol"],
            "Sharpe Ratio": period1["opt_sharpe"]
        },
        {
            "Optimization": "Optimization 2 - Rebalance",
            "Train Start": period2["train_start"],
            "Train End": period2["train_end"],
            "Hold Start": period2["hold_start"],
            "Hold End": period2["hold_end"],
            "Risk-free Rate": period2["risk_free_rate"],
            "Number of Assets": len(period2["asset_names"]),
            "Expected Annual Return": period2["opt_return"],
            "Annual Volatility": period2["opt_vol"],
            "Sharpe Ratio": period2["opt_sharpe"]
        }
    ])

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        # ===== INPUT & CLEAN DATA =====
        df.to_excel(writer, sheet_name="Cleaned_Data", index=False)
        price_table.to_excel(writer, sheet_name="Price_Table")
        price_train.to_excel(writer, sheet_name="Price_Train")
        price_test.to_excel(writer, sheet_name="Price_Test")

        # ===== RETURNS =====
        returns_train.to_excel(writer, sheet_name="Returns_Train")
        returns_test.to_excel(writer, sheet_name="Returns_Test")

        # ===== SUMMARY STATS =====
        summary.to_excel(writer, sheet_name="Summary_Stats", index=False)
        if not momentum_summary.empty:
            momentum_summary.to_excel(writer, sheet_name="Momentum_Filter", index=False)
        if not sma200_filter_summary.empty:
            sma200_filter_summary.to_excel(writer, sheet_name="SMA200_Filter_Detail", index=False)
        cov_matrix_daily.to_excel(writer, sheet_name="Cov_Matrix_Daily")
        corr_matrix.to_excel(writer, sheet_name="Correlation")

        # ===== OPTIMIZATION =====
        weights_df.to_excel(writer, sheet_name="Optimal_Weights", index=False)
        sector_weight_df.to_excel(writer, sheet_name="Sector_Weights", index=False)

        # ===== PORTFOLIO RESULTS =====
        portfolio_result.to_excel(writer, sheet_name="Portfolio_Compare", index=False)
        portfolio_summary.to_excel(writer, sheet_name="Portfolio_Summary", index=False)

        # ===== FEASIBLE & FRONTIER =====
        feasible_df.to_excel(writer, sheet_name="Feasible_Portfolios", index=False)
        frontier_df.to_excel(writer, sheet_name="Approx_Efficient_Frontier", index=False)

        # ===== MONTE CARLO =====
        output_summary.to_excel(writer, sheet_name="MonteCarlo_Summary", index=False)
        mc_df.to_excel(writer, sheet_name="MonteCarlo_Detail", index=False)

        # ===== BACKTEST =====
        backtest_summary.to_excel(writer, sheet_name="Backtest_Summary", index=False)
        cumulative_return.rename("Cumulative Growth of 1 Unit").to_frame().to_excel(
            writer, sheet_name="Backtest_Optimal"
        )
        equal_weight_benchmark_cumulative_return.rename("Cumulative Growth of 1 Unit").to_frame().to_excel(
            writer, sheet_name="Backtest_Equal"
        )
        benchmark_cumulative_return.rename("Cumulative Growth of 1 Unit").to_frame().to_excel(
            writer, sheet_name="Backtest_VN100"
        )

        # ===== COMPARISON =====
        comparison_df.to_excel(writer, sheet_name="Comparison")

        # ===== NEW REBALANCE OUTPUTS =====
        rebalance_schedule.to_excel(writer, sheet_name="Rebalance_Schedule", index=False)
        rebalanced_weights_df.to_excel(writer, sheet_name="Rebalanced_Weights", index=False)
        rebalanced_sector_weight_df.to_excel(writer, sheet_name="Rebalanced_Sector_Weights", index=False)
        rebalanced_portfolio_result.to_excel(writer, sheet_name="Rebalanced_Portfolio_Compare", index=False)
        rebalanced_portfolio_summary.to_excel(writer, sheet_name="Rebalanced_Portfolio_Summary", index=False)
        rebalanced_mc_summary.to_excel(writer, sheet_name="Rebalanced_MC_Summary", index=False)
        rebalanced_mc_detail.to_excel(writer, sheet_name="Rebalanced_MC_Detail", index=False)
        rebalanced_feasible.to_excel(writer, sheet_name="Rebalanced_Feasible", index=False)
        rebalanced_frontier.to_excel(writer, sheet_name="Rebalanced_Frontier", index=False)
        holding_period_returns.to_excel(writer, sheet_name="Holding_Period_Returns")
        period2["price_train"].to_excel(writer, sheet_name="Price_Train_Rebalance")
        period2["returns_train"].to_excel(writer, sheet_name="Returns_Train_Rebalance")
        period2["momentum_summary"].to_excel(writer, sheet_name="Momentum_Filter_Rebalance", index=False)
        period2["sma200_filter_summary"].to_excel(writer, sheet_name="SMA200_Filter_Rebalance", index=False)

    print_title("HOÀN THÀNH")
    print("Code đã chạy xong pipeline semi-annual rebalance với:")
    print("- Lần tối ưu 1: Train 2020–2024, hold 01/01/2025–30/06/2025")
    print("- Lần tối ưu 2: Train mở rộng 2020–30/06/2025, hold 01/07/2025–31/12/2025")
    print(f"- Max weight mỗi cổ phiếu = {max_weight_per_stock:.2%}")
    print(f"- Sector cap = benchmark + buffer ({sector_buffer:.2%})")
    print("- Monte Carlo dùng horizon 6 tháng sau mỗi lần tối ưu")
    print(f"Đã xuất file Excel tại: {output_file}")


if __name__ == "__main__":
    main()
