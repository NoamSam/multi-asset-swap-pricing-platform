import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime, timedelta

def load_curve_data(curve_file):
    """Load curve data from CSV file"""
    try:
        base_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        file_path = os.path.join(base_dir, "ressources", "futurs", curve_file)
        
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            df['date'] = pd.to_datetime(df['date'])
            return df.sort_values('date')
        else:
            st.error(f"Curve file not found: {curve_file}")
            return None
    except Exception as e:
        st.error(f"Error loading {curve_file}: {e}")
        return None

def interpolate_rate(df, target_date):
    """Interpolate rate for a specific date"""
    if df is None or df.empty:
        return 0.03  # Default rate
    
    target_date = pd.to_datetime(target_date)
    
    # If target date is before first date, use first rate
    if target_date <= df['date'].iloc[0]:
        return df['rate'].iloc[0] / 100
    
    # If target date is after last date, use last rate
    if target_date >= df['date'].iloc[-1]:
        return df['rate'].iloc[-1] / 100
    
    # Linear interpolation
    idx = df['date'].searchsorted(target_date)
    if idx == 0:
        return df['rate'].iloc[0] / 100
    
    date1, rate1 = df['date'].iloc[idx-1], df['rate'].iloc[idx-1]
    date2, rate2 = df['date'].iloc[idx], df['rate'].iloc[idx]
    
    # Linear interpolation
    weight = (target_date - date1) / (date2 - date1)
    interpolated_rate = rate1 + weight * (rate2 - rate1)
    
    return interpolated_rate / 100

def calculate_basis_swap_cashflows(notional, basis_spread, start_date, maturity_days, freq_3m_months, freq_6m_months, euribor_3m_df, euribor_6m_df, ois_df):
    """Calculate Basis Swap cash flows between EURIBOR 3M and 6M"""
    
    # Generate 3M payment dates based on selected frequency
    freq_3m_days = int(freq_3m_months * 30.44)  # Convert frequency to days
    num_3m_payments = int(maturity_days / freq_3m_days)
    payment_dates_3m = [
        start_date + timedelta(days=freq_3m_days * (i + 1))
        for i in range(num_3m_payments)
    ]
    
    # Generate 6M payment dates based on selected frequency
    freq_6m_days = int(freq_6m_months * 30.44)  # Convert frequency to days
    num_6m_payments = int(maturity_days / freq_6m_days)
    payment_dates_6m = [
        start_date + timedelta(days=freq_6m_days * (i + 1))
        for i in range(num_6m_payments)
    ]
    
    # Add final payment if there's a significant remaining period
    final_date = start_date + timedelta(days=maturity_days)
    if payment_dates_3m and (final_date - payment_dates_3m[-1]).days > freq_3m_days / 3:
        payment_dates_3m.append(final_date)
    if payment_dates_6m and (final_date - payment_dates_6m[-1]).days > freq_6m_days / 3:
        payment_dates_6m.append(final_date)
    
    # Combine all unique payment dates
    all_payment_dates = sorted(list(set(payment_dates_3m + payment_dates_6m)))
    
    cashflows = []
    
    for payment_date in all_payment_dates:
        is_3m_payment = payment_date in payment_dates_3m
        is_6m_payment = payment_date in payment_dates_6m
        
        # Calculate 3M leg payment (if applicable)
        euribor_3m_payment = 0
        euribor_3m_rate = 0
        if is_3m_payment:
            # Find period start for 3M
            idx_3m = payment_dates_3m.index(payment_date)
            period_start_3m = start_date if idx_3m == 0 else payment_dates_3m[idx_3m-1]
            period_days_3m = (payment_date - period_start_3m).days
            year_fraction_3m = period_days_3m / 360.0
            
            euribor_3m_rate = interpolate_rate(euribor_3m_df, period_start_3m)
            # Add basis spread to 3M rate
            euribor_3m_payment = notional * (euribor_3m_rate + basis_spread) * year_fraction_3m
        
        # Calculate 6M leg payment (if applicable)
        euribor_6m_payment = 0
        euribor_6m_rate = 0
        if is_6m_payment:
            # Find period start for 6M
            idx_6m = payment_dates_6m.index(payment_date)
            period_start_6m = start_date if idx_6m == 0 else payment_dates_6m[idx_6m-1]
            period_days_6m = (payment_date - period_start_6m).days
            year_fraction_6m = period_days_6m / 360.0
            
            euribor_6m_rate = interpolate_rate(euribor_6m_df, period_start_6m)
            euribor_6m_payment = notional * euribor_6m_rate * year_fraction_6m
        
        # Net payment (Receive 3M+spread, Pay 6M)
        net_payment = euribor_3m_payment - euribor_6m_payment
        
        # Discount factor - use OIS if available, otherwise EURIBOR 6M
        if ois_df is not None:
            discount_rate = interpolate_rate(ois_df, payment_date)
        else:
            discount_rate = interpolate_rate(euribor_6m_df, payment_date)
        
        time_to_payment = (payment_date - start_date).days / 365.0
        discount_factor = np.exp(-discount_rate * time_to_payment)
        
        # Payment type indicator
        payment_type = ""
        if is_3m_payment and is_6m_payment:
            payment_type = "3M+6M"
        elif is_3m_payment:
            payment_type = "3M only"
        elif is_6m_payment:
            payment_type = "6M only"
        
        cashflows.append({
            'payment_date': payment_date,
            'is_3m_payment': is_3m_payment,
            'is_6m_payment': is_6m_payment,
            'payment_type': payment_type,
            'euribor_3m_rate': euribor_3m_rate,
            'euribor_6m_rate': euribor_6m_rate,
            'euribor_3m_payment': euribor_3m_payment,
            'euribor_6m_payment': euribor_6m_payment,
            'net_payment': net_payment,
            'discount_factor': discount_factor,
            'discount_rate': discount_rate,
            'pv_3m': euribor_3m_payment * discount_factor,
            'pv_6m': euribor_6m_payment * discount_factor,
            'pv_net': net_payment * discount_factor,
            'basis_spread_bps': basis_spread * 10000,
            'market_basis_bps': (euribor_6m_rate - euribor_3m_rate) * 10000 if euribor_3m_rate > 0 and euribor_6m_rate > 0 else 0,
            'days_from_valuation': (payment_date - start_date).days,
            'period_label': f"P{len(cashflows)+1}"
        })
    
    return pd.DataFrame(cashflows)

def plot_curves_comparison(euribor_3m_df, euribor_6m_df, selected_date):
    """Plot EURIBOR 3M vs 6M curves and basis spread"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
    
    # Filter data around selected date for better visualization
    start_plot = selected_date - timedelta(days=30)
    end_plot = selected_date + timedelta(days=180)
    
    if euribor_3m_df is not None:
        euribor_3m_filtered = euribor_3m_df[(euribor_3m_df['date'] >= start_plot) & (euribor_3m_df['date'] <= end_plot)]
        if not euribor_3m_filtered.empty:
            ax1.plot(euribor_3m_filtered['date'], euribor_3m_filtered['rate'], 
                    label='EURIBOR 3M', color='blue', linewidth=2)
    
    if euribor_6m_df is not None:
        euribor_6m_filtered = euribor_6m_df[(euribor_6m_df['date'] >= start_plot) & (euribor_6m_df['date'] <= end_plot)]
        if not euribor_6m_filtered.empty:
            ax1.plot(euribor_6m_filtered['date'], euribor_6m_filtered['rate'], 
                    label='EURIBOR 6M', color='red', linewidth=2)
    
    # Mark selected date
    ax1.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7, 
                label=f'Valuation Date: {selected_date.strftime("%Y-%m-%d")}')
    
    ax1.set_title('EURIBOR Curves - 3M vs 6M')
    ax1.set_ylabel('Rate (%)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Basis spread plot (6M - 3M)
    if euribor_3m_df is not None and euribor_6m_df is not None:
        euribor_3m_display = euribor_3m_df[(euribor_3m_df['date'] >= start_plot) & (euribor_3m_df['date'] <= end_plot)].copy()
        euribor_6m_display = euribor_6m_df[(euribor_6m_df['date'] >= start_plot) & (euribor_6m_df['date'] <= end_plot)].copy()
        
        if not euribor_3m_display.empty and not euribor_6m_display.empty:
            euribor_3m_display = euribor_3m_display.sort_values('date')
            euribor_6m_display = euribor_6m_display.sort_values('date')
            
            merged_df = pd.merge(euribor_3m_display, euribor_6m_display, on='date', how='outer', suffixes=('_3m', '_6m'))
            merged_df = merged_df.sort_values('date')
            
            merged_df['rate_3m'] = merged_df['rate_3m'].fillna(method='ffill').fillna(method='bfill')
            merged_df['rate_6m'] = merged_df['rate_6m'].fillna(method='ffill').fillna(method='bfill')
            
            merged_df = merged_df.dropna(subset=['rate_3m', 'rate_6m'])
            
            if not merged_df.empty:
                # Calculate basis spread (6M - 3M) in basis points
                basis_spread_bps = merged_df['rate_6m'] - merged_df['rate_3m']
                
                ax2.plot(merged_df['date'], basis_spread_bps, 
                        color='purple', linewidth=2, label='6M-3M Basis (bps)')
                ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
                
                mean_basis = basis_spread_bps.mean()
                ax2.axhline(y=mean_basis, color='orange', linestyle=':', alpha=0.7, 
                           label=f'Mean: {mean_basis:.2f} bps')
            else:
                ax2.text(0.5, 0.5, 'No overlapping data for basis calculation', 
                        ha='center', va='center', transform=ax2.transAxes, 
                        fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        else:
            ax2.text(0.5, 0.5, 'Insufficient data in selected date range', 
                    ha='center', va='center', transform=ax2.transAxes, 
                    fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    else:
        ax2.text(0.5, 0.5, 'Missing curve data for basis calculation', 
                ha='center', va='center', transform=ax2.transAxes, 
                fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="red", alpha=0.7))
    
    ax2.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
    ax2.set_title('EURIBOR Basis Spread (6M - 3M)')
    ax2.set_ylabel('Basis Spread (bps)')
    ax2.set_xlabel('Date')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_cashflow_analysis(cashflows_df):
    """Plot basis swap cash flow analysis"""
    if cashflows_df.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, 'No cash flow data available', 
                ha='center', va='center', transform=ax.transAxes, fontsize=16)
        return fig
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 6))
    
    # Cash flows over time
    width = 0.35
    x_pos = np.arange(len(cashflows_df))
    
    ax1.bar(x_pos - width/2, cashflows_df['euribor_3m_payment'], 
            width, alpha=0.7, label='3M+Spread Leg', color='blue')
    ax1.bar(x_pos + width/2, cashflows_df['euribor_6m_payment'], 
            width, alpha=0.7, label='6M Leg', color='red')
    ax1.set_title('Cash Flows by Payment Date')
    ax1.set_ylabel('Cash Flow (€)')
    ax1.set_xlabel('Payment')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Net cash flows with payment type colors
    net_payments = cashflows_df['net_payment'].values
    payment_types = cashflows_df['payment_type'].values
    colors = []
    for i, payment_type in enumerate(payment_types):
        if payment_type == '3M+6M':
            colors.append('purple')
        elif payment_type == '3M only':
            colors.append('blue')
        elif payment_type == '6M only':
            colors.append('red')
        else:
            colors.append('gray')
    
    bars = ax2.bar(x_pos, net_payments, color=colors, alpha=0.7)
    
    ax2.set_title('Net Cash Flows (3M+Spread - 6M)')
    ax2.set_ylabel('Net Cash Flow (€)')
    ax2.set_xlabel('Payment')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.grid(True, alpha=0.3)
    
    # Add legend for payment types
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='purple', alpha=0.7, label='3M+6M'),
                      Patch(facecolor='blue', alpha=0.7, label='3M only'),
                      Patch(facecolor='red', alpha=0.7, label='6M only')]
    ax2.legend(handles=legend_elements, loc='upper right')
    
    # Rate evolution and basis spread
    ax3.plot(x_pos, cashflows_df['euribor_3m_rate'] * 100, 
             'o-', label='EURIBOR 3M (%)', color='blue', linewidth=2, markersize=4)
    ax3.plot(x_pos, cashflows_df['euribor_6m_rate'] * 100, 
             'o-', label='EURIBOR 6M (%)', color='red', linewidth=2, markersize=4)
    ax3.plot(x_pos, cashflows_df['market_basis_bps'], 
             's-', label='Market Basis (bps)', color='purple', linewidth=2, markersize=4)
    ax3.set_title('Rate Evolution & Market Basis')
    ax3.set_ylabel('Rate (%) / Basis (bps)')
    ax3.set_xlabel('Payment')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Empty plot for layout balance
    ax4.axis('off')
    
    plt.tight_layout()
    return fig

def calculate_par_basis_spread(notional, start_date, maturity_days, freq_3m_months, freq_6m_months, euribor_3m_df, euribor_6m_df, ois_df):
    """Calculate the par basis spread that makes PV(3M leg) = PV(6M leg + spread)"""
    
    # Generate 3M payment dates
    freq_3m_days = int(freq_3m_months * 30.44)
    num_3m_payments = int(maturity_days / freq_3m_days)
    payment_dates_3m = [
        start_date + timedelta(days=freq_3m_days * (i + 1))
        for i in range(num_3m_payments)
    ]
    
    # Generate 6M payment dates
    freq_6m_days = int(freq_6m_months * 30.44)
    num_6m_payments = int(maturity_days / freq_6m_days)
    payment_dates_6m = [
        start_date + timedelta(days=freq_6m_days * (i + 1))
        for i in range(num_6m_payments)
    ]
    
    pv_3m_leg = 0
    pv_6m_leg = 0
    pv_spread_factor = 0
    
    # Calculate PV of 3M leg (without spread)
    for i, payment_date in enumerate(payment_dates_3m):
        period_start = start_date if i == 0 else payment_dates_3m[i-1]
        period_days = (payment_date - period_start).days
        year_fraction = period_days / 360.0
        
        euribor_3m_rate = interpolate_rate(euribor_3m_df, period_start)
        payment_3m = notional * euribor_3m_rate * year_fraction
        
        # Discount factor
        if ois_df is not None:
            discount_rate = interpolate_rate(ois_df, payment_date)
        else:
            discount_rate = interpolate_rate(euribor_6m_df, payment_date)
        
        time_to_payment = (payment_date - start_date).days / 365.0
        discount_factor = np.exp(-discount_rate * time_to_payment)
        
        pv_3m_leg += payment_3m * discount_factor
        
        # Also accumulate spread factor for 3M leg
        pv_spread_factor += notional * year_fraction * discount_factor
    
    # Calculate PV of 6M leg
    for i, payment_date in enumerate(payment_dates_6m):
        period_start = start_date if i == 0 else payment_dates_6m[i-1]
        period_days = (payment_date - period_start).days
        year_fraction = period_days / 360.0
        
        euribor_6m_rate = interpolate_rate(euribor_6m_df, period_start)
        payment_6m = notional * euribor_6m_rate * year_fraction
        
        # Discount factor
        if ois_df is not None:
            discount_rate = interpolate_rate(ois_df, payment_date)
        else:
            discount_rate = interpolate_rate(euribor_6m_df, payment_date)
        
        time_to_payment = (payment_date - start_date).days / 365.0
        discount_factor = np.exp(-discount_rate * time_to_payment)
        
        pv_6m_leg += payment_6m * discount_factor
    
    # Par basis spread calculation: spread needed to make PV(3M+spread) = PV(6M)
    par_basis_spread = (pv_6m_leg - pv_3m_leg) / pv_spread_factor if pv_spread_factor > 0 else 0
    
    return par_basis_spread, pv_3m_leg, pv_6m_leg, pv_spread_factor

def run():
    st.header("Basis Swap")
    
    # Load market data
    euribor_3m_df = load_curve_data("eur/euribor_3m.csv")
    euribor_6m_df = load_curve_data("eur/euribor_6m.csv")
    ois_df = load_curve_data("eur/ois_eur.csv")  # For discounting
    
    # Swap direction toggle - placed at header level
    col_title, col_toggle = st.columns([3, 1])
    with col_title:
        pass  # Keep title space
    with col_toggle:
        swap_direction = st.toggle("Reverse Legs", value=False, help="Switch 3M and 6M leg positions")
    
    # Update subtitle based on direction
    if swap_direction:
        st.subheader("EURIBOR 6M vs EURIBOR 3M")
    else:
        st.subheader("EURIBOR 3M vs EURIBOR 6M")
    
    # Sidebar parameters
    with st.sidebar:
        st.header("Basis Swap Parameters")
        
        # Contract details
        notional = st.number_input("Notional (€)", value=1_000_000, step=100_000)
        
        # Rate input method
        rate_method = st.radio("Rate Method", ["Manual Fixed Rate", "Par Swap Rate (Zero NPV)"])
        
        # Basis spread input - positioned after rate method
        if rate_method == "Manual Fixed Rate":
            basis_spread = st.number_input("Basis Spread (bps)", value=25.0, step=1.0) / 10000
            use_par_spread = False
        else:
            # For par spread, we'll show a placeholder that gets updated later
            basis_spread_placeholder = st.empty()
            use_par_spread = True
            basis_spread = 0.0025  # Temporary value, will be updated

        # Maturity options
        st.subheader("Maturity Options")
        maturity_options = {
            "6 Months": 180,
            "1 Year (Standard)": 365,
            "2 Years": 730,
            "3 Years": 1095,
            "5 Years": 1825,
            "Custom (Days)": 0
        }
        
        maturity_choice = st.selectbox("Select Maturity", list(maturity_options.keys()), index=1)  # Default to 1 Year
        
        if maturity_choice == "Custom (Days)":
            maturity_days = st.number_input("Custom Maturity (Days)", value=365, min_value=90, max_value=3650, step=1)
        else:
            maturity_days = maturity_options[maturity_choice]
        
        # Payment frequency options
        freq_options = {
            "Annually": 12,
            "Semi-annually (6M)": 6,
            "Quarterly (3M)": 3,
            "Bi-monthly (2M)": 2,
            "Monthly (1M)": 1,
            "Semi-monthly": 0.5,
            "Weekly": 0.25,
            "Daily": 1/30.44
        }
        
        freq_3m_label = st.selectbox("3M Leg Payment Frequency", list(freq_options.keys()), index=2)  # Default to Quarterly
        freq_3m_months = freq_options[freq_3m_label]
        
        freq_6m_label = st.selectbox("6M Leg Payment Frequency", list(freq_options.keys()), index=1)  # Default to Semi-annually
        freq_6m_months = freq_options[freq_6m_label]
        
        st.markdown("---")
        
        # Date selection
        st.subheader("Valuation Date")
        if euribor_3m_df is not None:
            min_date = euribor_3m_df['date'].min().date()
            max_date = euribor_3m_df['date'].max().date()
            
            selected_date = st.date_input(
                "Select valuation date",
                value=min_date + timedelta(days=30),
                min_value=min_date,
                max_value=max_date
            )
        else:
            selected_date = datetime.now().date()
        
        selected_datetime = pd.to_datetime(selected_date)
        maturity_date = selected_datetime + timedelta(days=maturity_days)
        
        # Update par spread display if Par Swap Rate is selected
        if rate_method == "Par Swap Rate (Zero NPV)" and euribor_3m_df is not None and euribor_6m_df is not None:
            # Calculate par spread with current parameters
            calculated_par_spread, _, _, _ = calculate_par_basis_spread(
                notional, selected_datetime, maturity_days, freq_3m_months, freq_6m_months, 
                euribor_3m_df, euribor_6m_df, ois_df
            )
            
            # Update the placeholder with the calculated par spread
            with basis_spread_placeholder.container():
                st.number_input("Basis Spread (bps)", 
                               value=calculated_par_spread*10000, 
                               step=1.0, 
                               disabled=True, 
                               key="par_spread_display",
                               help="Automatically calculated par spread for zero NPV")
            basis_spread = calculated_par_spread

        st.markdown("---")
        st.subheader("Market Data Status")
        if euribor_3m_df is not None:
            st.success(f"✅ EURIBOR 3M: {len(euribor_3m_df)} points")
        else:
            st.error("❌ EURIBOR 3M data not available")
            
        if euribor_6m_df is not None:
            st.success(f"✅ EURIBOR 6M: {len(euribor_6m_df)} points")
        else:
            st.error("❌ EURIBOR 6M data not available")
            
        if ois_df is not None:
            st.success(f"✅ OIS EUR: {len(ois_df)} points (discounting)")
        else:
            st.warning("⚠️ OIS EUR not available, using EURIBOR 6M for discounting")

    # Main content layout
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("Market Rates & Basis Analysis")
        
        if euribor_3m_df is not None and euribor_6m_df is not None:
            # Get current rates for selected date
            euribor_3m_rate = interpolate_rate(euribor_3m_df, selected_datetime)
            euribor_6m_rate = interpolate_rate(euribor_6m_df, selected_datetime)
            
            # Calculate par spread for display
            if ois_df is not None:
                par_spread, _, _, _ = calculate_par_basis_spread(
                    notional, selected_datetime, maturity_days, freq_3m_months, freq_6m_months,
                    euribor_3m_df, euribor_6m_df, ois_df
                )
            else:
                par_spread = 0.0
            
            market_basis = euribor_6m_rate - euribor_3m_rate
            contract_basis = basis_spread
            basis_difference = contract_basis - market_basis
            
            # Display current market rates and par spread
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric("EURIBOR 3M Rate", f"{euribor_3m_rate*100:.3f}%")
            with metric_col2:
                st.metric("EURIBOR 6M Rate", f"{euribor_6m_rate*100:.3f}%")
            with metric_col3:
                st.metric("Par Basis Spread", f"{par_spread*10000:.2f} bps", "Zero NPV Spread")
            
            # Show spread differential analysis
            if not use_par_spread:
                spread_diff_bps = (basis_spread - par_spread) * 10000
                if spread_diff_bps > 2:
                    spread_status = "Above Par (3M receiver pays premium)"
                elif spread_diff_bps < -2:
                    spread_status = "Below Par (6M payer pays premium)"
                else:
                    spread_status = "Near Par (Fair value)"
                
                st.info(f"💡 **Spread Analysis**: Basis spread ({basis_spread*10000:.2f} bps) vs Par spread ({par_spread*10000:.2f} bps) = {spread_diff_bps:+.2f} bps. {spread_status}")

            metric_col4, metric_col5, metric_col6 = st.columns(3)
            with metric_col4:
                st.metric("Contract Basis", f"{contract_basis*10000:.1f} bps")
            with metric_col5:
                delta_bps = basis_difference * 10000
                # Clearer status descriptions
                if delta_bps > 0:
                    status = "Favorable (Above Market)"
                elif delta_bps < 0:
                    status = "Unfavorable (Below Market)"
                else:
                    status = "At Market"
                    
                st.metric("Basis Difference", f"{delta_bps:+.1f} bps", status)
            with metric_col6:
                term_premium = market_basis
                st.metric("Term Premium", f"{term_premium*10000:.1f} bps")
            
            # Calculate Basis Swap
            cashflows_df = calculate_basis_swap_cashflows(
                notional, basis_spread, selected_datetime, maturity_days, 
                freq_3m_months, freq_6m_months, euribor_3m_df, euribor_6m_df, ois_df
            )
            
            # Basis Swap valuation
            if not cashflows_df.empty:
                total_pv_3m = cashflows_df['pv_3m'].sum()
                total_pv_6m = cashflows_df['pv_6m'].sum()
                
                # Reverse calculation if swap direction is reversed
                if swap_direction:
                    basis_swap_value = total_pv_6m - total_pv_3m  # Receive 6M, pay 3M+spread
                else:
                    basis_swap_value = total_pv_3m - total_pv_6m  # Receive 3M+spread, pay 6M
                
                st.subheader("Basis Swap Valuation")
                val_col1, val_col2, val_col3 = st.columns(3)
                with val_col1:
                    if swap_direction:
                        st.metric("PV 6M Leg (Receive)", f"{total_pv_6m:,.2f} €")
                    else:
                        st.metric("PV 3M+Spread Leg (Receive)", f"{total_pv_3m:,.2f} €")
                with val_col2:
                    if swap_direction:
                        st.metric("PV 3M+Spread Leg (Pay)", f"{total_pv_3m:,.2f} €")
                    else:
                        st.metric("PV 6M Leg (Pay)", f"{total_pv_6m:,.2f} €")
                with val_col3:
                    if basis_swap_value > 0:
                        st.metric("Basis Swap Value", f"{basis_swap_value:,.2f} €", "Positive (Gain)")
                    else:
                        st.metric("Basis Swap Value", f"{basis_swap_value:,.2f} €", "Negative (Loss)")
                
                # Contract Summary
                st.subheader("Contract Summary")
                summary_col1, summary_col2 = st.columns(2)
                with summary_col1:
                    st.write(f"**Notional:** €{notional:,}")
                    st.write(f"**Basis Spread:** {basis_spread*10000:.1f} bps")
                    st.write(f"**Maturity:** {maturity_days} days ({maturity_days/365:.2f} years)")
                    st.write(f"**Maturity Date:** {maturity_date.strftime('%Y-%m-%d')}")
                with summary_col2:
                    st.write(f"**3M Leg Frequency:** {freq_3m_label}")
                    st.write(f"**6M Leg Frequency:** {freq_6m_label}")
                    st.write(f"**Total Cashflows:** {len(cashflows_df)}")
                    st.write(f"**Valuation Date:** {selected_date}")
                
                # Payment schedule info
                num_3m_only = len(cashflows_df[cashflows_df['payment_type'] == '3M only'])
                num_6m_only = len(cashflows_df[cashflows_df['payment_type'] == '6M only'])
                num_both = len(cashflows_df[cashflows_df['payment_type'] == '3M+6M'])
                
                st.info(f"📅 Payment Schedule: {num_3m_only} 3M-only, {num_6m_only} 6M-only, {num_both} combined payments")
            
            else:
                st.error("Cannot calculate cash flows")
        
        else:
            st.error("Cannot perform calculations without EURIBOR curve data")
    
    with col2:
        # Market Analysis
        if euribor_3m_df is not None and euribor_6m_df is not None:
            fig_curves = plot_curves_comparison(euribor_3m_df, euribor_6m_df, selected_datetime)
            st.pyplot(fig_curves)
        
        # Cash Flow Analysis
        if euribor_3m_df is not None and euribor_6m_df is not None and 'cashflows_df' in locals() and not cashflows_df.empty:
            fig_cashflows = plot_cashflow_analysis(cashflows_df)
            st.pyplot(fig_cashflows)
            
            # Cash flows table in expander
            with st.expander("Detailed Cash Flows"):
                display_df = cashflows_df.copy()
                display_df['payment_date'] = display_df['payment_date'].dt.strftime('%Y-%m-%d')
                
                # Format numeric columns for display
                numeric_cols = ['euribor_3m_payment', 'euribor_6m_payment', 'net_payment', 
                               'pv_3m', 'pv_6m', 'pv_net']
                for col in numeric_cols:
                    display_df[col] = display_df[col].apply(lambda x: f"€{x:,.2f}")
                
                rate_cols = ['euribor_3m_rate', 'euribor_6m_rate', 'discount_rate']
                for col in rate_cols:
                    display_df[col] = display_df[col].apply(lambda x: f"{x*100:.4f}%")
                
                display_df['discount_factor'] = display_df['discount_factor'].apply(lambda x: f"{x:.6f}")
                display_df['basis_spread_bps'] = display_df['basis_spread_bps'].apply(lambda x: f"{x:.1f}")
                display_df['market_basis_bps'] = display_df['market_basis_bps'].apply(lambda x: f"{x:.1f}")
                
                st.dataframe(display_df, use_container_width=True)
                
                # CSV Download Button
                csv_data = cashflows_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Cash Flows as CSV",
                    data=csv_data,
                    file_name=f"BasisSwap_CashFlows_{selected_date}_{maturity_days}days.csv",
                    mime="text/csv"
                )
        else:
            st.info("Charts will appear here when data is available")
    
    # Information section
    with st.expander("About Basis Swaps"):
        if 'cashflows_df' in locals() and not cashflows_df.empty:
            st.markdown(f"""
            ### Basis Swap - EURIBOR 3M vs EURIBOR 6M
            
            A Basis Swap exchanges floating rate cash flows between different tenors of the same reference rate.
            
            **Current Configuration:**
            - **3M Leg Frequency:** {freq_3m_label} ({1/freq_3m_months:.1f} payments per month)
            - **6M Leg Frequency:** {freq_6m_label} ({1/freq_6m_months:.1f} payments per month)
            - **Total Payments:** {len(cashflows_df)} actual payments
            - **Maturity:** {maturity_days} days ({maturity_date.strftime('%Y-%m-%d')})
            
            **Structure:**
            - **Receive:** EURIBOR 3M + {basis_spread*10000:.1f} bps on €{notional:,}
            - **Pay:** EURIBOR 6M (flat) on €{notional:,}
            
            **Key Concepts:**
            
            **Term Premium:**
            - EURIBOR 6M typically trades higher than EURIBOR 3M
            - Reflects liquidity and credit risk differences
            - Market basis = 6M rate - 3M rate = {market_basis*10000:.1f} bps
            
            **Data Analysis:**
            - 3M Rate: {euribor_3m_rate*100:.4f}%
            - 6M Rate: {euribor_6m_rate*100:.4f}%
            - Actual Difference: {(euribor_6m_rate - euribor_3m_rate)*10000:.2f} bps
            
            **Payment Schedule:**
            - **3M only:** Payments when only 3M leg resets ({num_3m_only} payments)
            - **6M only:** Payments when only 6M leg resets ({num_6m_only} payments)
            - **3M+6M:** Payments when both legs reset ({num_both} overlap payments)
            
            **Basis Spread:**
            - Additional spread on 3M leg: {basis_spread*10000:.1f} bps
            - Contract vs Market: {basis_difference*10000:+.1f} bps difference
            - {'Favorable (receiver gets extra spread)' if basis_difference > 0 else 'Unfavorable (receiver gets less than market)' if basis_difference < 0 else 'At market (fair value)'}
            
            **Basis Difference Explanation:**
            - **Positive (+):** Contract basis > Market basis → Receiver gets better deal
            - **Negative (-):** Contract basis < Market basis → Payer gets better deal  
            - **Zero (0):** Contract basis = Market basis → Fair market value
            - Market basis currently: {market_basis*10000:.1f} bps
            - Your contract basis: {contract_basis*10000:.1f} bps

            **Potential Issues if Market Basis = 0:**
            - Both curves may have identical rates on the selected date
            - Data interpolation may be using default values
            - Curves may be missing data points near the valuation date
            - Check the debug information above for data availability
            
            **Risk Factors:**
            - **Basis Risk:** Changes in 6M-3M spread
            - **Reset Frequency Risk:** Different reset frequencies
            - **Liquidity Risk:** Different market liquidity between tenors
            
            **Valuation:**
            - Project cash flows for both legs
            - Discount using OIS curve (risk-free rate)
            - Value = PV(3M+Spread Leg) - PV(6M Leg) = €{basis_swap_value:,.2f}
            
            **Market Applications:**
            - **Asset-Liability Matching:** Match funding/investment tenors
            - **Basis Trading:** Profit from basis spread movements
            - **Risk Management:** Hedge basis exposure in loan portfolios
            """)
        else:
            st.markdown("""
            ### Basis Swap - EURIBOR 3M vs EURIBOR 6M
            
            A Basis Swap exchanges floating rate cash flows between different tenors of the same reference rate.
            
            Configure the parameters in the sidebar to see detailed analysis.
            
            **Note:** If market basis shows as 0, this could indicate:
            - Missing or identical curve data
            - Need to check data file availability
            - Interpolation falling back to default rates
            """)