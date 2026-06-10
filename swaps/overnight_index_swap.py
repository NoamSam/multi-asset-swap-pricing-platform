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

def calculate_ois_cashflows(notional, fixed_rate, start_date, maturity_days, freq_months, ois_df):
    """Calculate OIS cash flows for fixed and floating legs"""
    
    # Generate payment dates
    freq_days = int(freq_months * 30.44)  # Convert frequency to days
    total_payments = int(maturity_days / freq_days)
    
    payment_dates = [
        start_date + timedelta(days=freq_days * (i + 1))
        for i in range(total_payments)
    ]
    
    cashflows = []
    
    for i, payment_date in enumerate(payment_dates):
        # Period start date (previous payment date or start date)
        period_start = start_date if i == 0 else payment_dates[i-1]
        period_days = (payment_date - period_start).days
        year_fraction = period_days / 360.0  # ACT/360 convention
        
        # Fixed leg payment
        fixed_payment = notional * fixed_rate * year_fraction
        
        # Floating leg payment (OIS compounded overnight rate)
        # For simplification, we use the OIS rate as the compounded overnight rate
        ois_rate = interpolate_rate(ois_df, period_start)
        floating_payment = notional * ois_rate * year_fraction
        
        # Discount factor using OIS curve (same curve for floating leg and discounting)
        discount_ois_rate = interpolate_rate(ois_df, payment_date)
        time_to_payment = (payment_date - start_date).days / 365.0
        discount_factor = np.exp(-discount_ois_rate * time_to_payment)
        
        cashflows.append({
            'payment_date': payment_date,
            'period_start': period_start,
            'year_fraction': year_fraction,
            'fixed_payment': fixed_payment,
            'floating_payment': floating_payment,
            'net_payment': floating_payment - fixed_payment,  # Receive floating, pay fixed
            'discount_factor': discount_factor,
            'pv_fixed': fixed_payment * discount_factor,
            'pv_floating': floating_payment * discount_factor,
            'pv_net': (floating_payment - fixed_payment) * discount_factor,
            'ois_rate': ois_rate,
            'discount_ois_rate': discount_ois_rate,
            'days_from_valuation': (payment_date - start_date).days,
            'period_label': f"P{i+1}",
            'period_days': period_days
        })
    
    return pd.DataFrame(cashflows)

def plot_curves_comparison(ois_df, selected_date):
    """Plot OIS EUR curve and rate evolution"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
    
    # Filter data around selected date for better visualization
    start_plot = selected_date - timedelta(days=30)
    end_plot = selected_date + timedelta(days=180)
    
    if ois_df is not None:
        ois_filtered = ois_df[(ois_df['date'] >= start_plot) & (ois_df['date'] <= end_plot)]
        if not ois_filtered.empty:
            ax1.plot(ois_filtered['date'], ois_filtered['rate'], 
                    label='OIS EUR (€STR)', color='blue', linewidth=2)
    
    # Mark selected date
    ax1.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7, 
                label=f'Valuation Date: {selected_date.strftime("%Y-%m-%d")}')
    
    ax1.set_title('OIS EUR Curve (€STR Overnight Rate)')
    ax1.set_ylabel('Rate (%)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Rate volatility and trends
    if ois_df is not None and not ois_filtered.empty:
        # Calculate daily rate changes
        ois_changes = ois_filtered['rate'].diff().dropna()
        
        if len(ois_changes) > 1:
            ax2.plot(ois_filtered['date'][1:], ois_changes, 
                    color='orange', linewidth=1.5, label='Daily Rate Changes (bps)')
            ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            
            # Add some statistics
            mean_change = ois_changes.mean()
            std_change = ois_changes.std()

            ax2.fill_between(ois_filtered['date'][1:], 
                           mean_change - std_change, mean_change + std_change, 
                           alpha=0.2, color='gray', label=f'±1σ: {std_change:.2f} bps')
        else:
            ax2.text(0.5, 0.5, 'Insufficient data for volatility analysis', 
                    ha='center', va='center', transform=ax2.transAxes, 
                    fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    else:
        ax2.text(0.5, 0.5, 'No OIS data available', 
                ha='center', va='center', transform=ax2.transAxes, 
                fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="red", alpha=0.7))
    
    ax2.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
    ax2.set_title('OIS Rate Volatility & Changes')
    ax2.set_ylabel('Rate Change (bps)')
    ax2.set_xlabel('Date')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_cashflow_analysis(cashflows_df):
    """Plot OIS cash flow analysis"""
    if cashflows_df.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, 'No cash flow data available', 
                ha='center', va='center', transform=ax.transAxes, fontsize=16)
        return fig
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 6))
    
    # Cash flows over time
    width = 0.35
    x_pos = np.arange(len(cashflows_df))
    
    ax1.bar(x_pos - width/2, cashflows_df['fixed_payment'], 
            width, alpha=0.7, label='Fixed Leg', color='blue')
    ax1.bar(x_pos + width/2, cashflows_df['floating_payment'], 
            width, alpha=0.7, label='Floating Leg (OIS)', color='green')
    ax1.set_title('Cash Flows by Payment Date')
    ax1.set_ylabel('Cash Flow (€)')
    ax1.set_xlabel('Payment')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Net cash flows
    net_payments = cashflows_df['net_payment'].values
    colors = ['green' if x > 0 else 'red' for x in net_payments]
    ax2.bar(x_pos, net_payments, color=colors, alpha=0.7)
    ax2.set_title('Net Cash Flows (Floating OIS - Fixed)')
    ax2.set_ylabel('Net Cash Flow (€)')
    ax2.set_xlabel('Payment')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.grid(True, alpha=0.3)
    
    # OIS rate evolution
    ax3.plot(x_pos, cashflows_df['ois_rate'] * 100, 
             'o-', label='OIS Rate (%)', color='blue', linewidth=2, markersize=4)
    ax3.plot(x_pos, cashflows_df['discount_ois_rate'] * 100, 
             's-', label='Discount Rate (%)', color='purple', linewidth=2, markersize=4)
    ax3.set_title('OIS Rate Evolution')
    ax3.set_ylabel('Rate (%)')
    ax3.set_xlabel('Payment')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Empty plot for layout balance
    ax4.axis('off')
    
    plt.tight_layout()
    return fig

def run():
    st.header("Overnight Index Swap (OIS)")
    
    # Load market data
    ois_df = load_curve_data("eur/ois_eur.csv")
    
    # Swap direction toggle - placed at header level
    col_title, col_toggle = st.columns([3, 1])
    with col_title:
        pass  # Keep title space
    with col_toggle:
        swap_direction = st.toggle("Reverse Legs", value=False, help="Switch fixed and floating positions")
    
    # Update subtitle based on direction
    if swap_direction:
        st.subheader("Fixed Rate vs €STR Overnight Rate")
    else:
        st.subheader("OIS EUR - €STR Overnight Rate")

    # Sidebar parameters
    with st.sidebar:
        st.header("OIS Parameters")
        
        # Contract details
        notional = st.number_input("Notional (€)", value=1_000_000, step=100_000)
        
        # Rate input method
        rate_method = st.radio("Rate Method", ["Manual Fixed Rate", "Par Swap Rate (Zero NPV)"])
        
        # Fixed rate input - positioned after rate method
        if rate_method == "Manual Fixed Rate":
            fixed_rate = st.number_input("Fixed Rate (%)", value=2.5, step=0.01) / 100
        else:
            # For par rate, show disabled field (would need par calculation implementation)
            st.number_input("Fixed Rate (%)", value=2.5, step=0.01, disabled=True, 
                           help="Par OIS rate calculation not yet implemented")
            fixed_rate = 0.025

        # Maturity in days (default to 180 days = 6 months)
        maturity_days = st.number_input("Maturity (Days)", value=180, min_value=7, max_value=10950, step=1)
        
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
        freq_label = st.selectbox("Payment Frequency", list(freq_options.keys()), index=2)  # Default to Quarterly
        freq_months = freq_options[freq_label]

        st.markdown("---")

        # Date selection
        st.subheader("Valuation Date")
        if ois_df is not None:
            min_date = ois_df['date'].min().date()
            max_date = ois_df['date'].max().date()
            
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
        
        st.markdown("---")
        st.subheader("Market Data Status")
        if ois_df is not None:
            st.success(f"✅ OIS EUR: {len(ois_df)} points")
            st.write(f"📅 Period: {ois_df['date'].min().strftime('%Y-%m-%d')} to {ois_df['date'].max().strftime('%Y-%m-%d')}")
        else:
            st.error("❌ OIS EUR data not available")

    # Main content layout
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("Market Rates & OIS Valuation")
        
        if ois_df is not None:
            # Get OIS rate for selected date
            ois_rate = interpolate_rate(ois_df, selected_datetime)
            
            # Create metrics in columns
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric("OIS EUR Rate (€STR)", f"{ois_rate*100:.3f}%")
            with metric_col2:
                rate_diff_bps = (ois_rate - fixed_rate) * 10000
                st.metric("vs Fixed Rate", f"{rate_diff_bps:+.1f} bps", 
                         "Floating above Fixed" if rate_diff_bps > 0 else "Floating below Fixed")
            with metric_col3:
                st.metric("Fixed Rate", f"{fixed_rate*100:.3f}%")
            
            # Calculate OIS
            cashflows_df = calculate_ois_cashflows(
                notional, fixed_rate, selected_datetime, maturity_days, freq_months, ois_df
            )
            
            # OIS valuation
            if not cashflows_df.empty:
                total_pv_fixed = cashflows_df['pv_fixed'].sum()
                total_pv_floating = cashflows_df['pv_floating'].sum()
                
                # Reverse calculation if swap direction is reversed
                if swap_direction:
                    ois_value = total_pv_fixed - total_pv_floating  # Pay floating, receive fixed
                else:
                    ois_value = total_pv_floating - total_pv_fixed  # Receive floating, pay fixed
                
                st.subheader("OIS Valuation")
                val_col1, val_col2, val_col3 = st.columns(3)
                with val_col1:
                    if swap_direction:
                        st.metric("PV Floating Leg (Pay)", f"{total_pv_floating:,.2f} €")
                    else:
                        st.metric("PV Fixed Leg (Pay)", f"{total_pv_fixed:,.2f} €")
                with val_col2:
                    if swap_direction:
                        st.metric("PV Fixed Leg (Receive)", f"{total_pv_fixed:,.2f} €")
                    else:
                        st.metric("PV Floating Leg (Receive)", f"{total_pv_floating:,.2f} €")
                with val_col3:
                    if ois_value > 0:
                        st.metric("OIS Value", f"{ois_value:,.2f} €", "Positive (Gain)")
                    else:
                        st.metric("OIS Value", f"{ois_value:,.2f} €", "Negative (Loss)")

                # Contract Summary
                st.subheader("Contract Summary")
                summary_col1, summary_col2 = st.columns(2)
                with summary_col1:
                    st.write(f"**Notional:** €{notional:,}")
                    st.write(f"**Fixed Rate:** {fixed_rate*100:.3f}%")
                    st.write(f"**Maturity:** {maturity_days} days ({maturity_days/365:.2f} years)")
                    st.write(f"**Maturity Date:** {maturity_date.strftime('%Y-%m-%d')}")
                with summary_col2:
                    st.write(f"**Payment Frequency:** {freq_label}")
                    st.write(f"**Total Payments:** {len(cashflows_df)}")
                    st.write(f"**Valuation Date:** {selected_date}")
                    st.write(f"**Current OIS Rate:** {ois_rate*100:.3f}%")
                
                # Payment schedule info
                if len(cashflows_df) > 0:
                    first_payment_date = cashflows_df.iloc[0]['payment_date']
                    days_to_first_payment = cashflows_df.iloc[0]['days_from_valuation']
                    st.info(f"🔍 First payment: {first_payment_date.strftime('%Y-%m-%d')} ({days_to_first_payment} days after valuation)")
                
            else:
                st.error("Cannot calculate cash flows")
        
        else:
            st.error("Cannot perform calculations without OIS curve data")
    
    with col2:
        # Market Analysis
        if ois_df is not None:
            fig_curves = plot_curves_comparison(ois_df, selected_datetime)
            st.pyplot(fig_curves)
        
        # Cash Flow Analysis
        if ois_df is not None and 'cashflows_df' in locals() and not cashflows_df.empty:
            fig_cashflows = plot_cashflow_analysis(cashflows_df)
            st.pyplot(fig_cashflows)
            
            # Cash flows table in expander
            with st.expander("Detailed Cash Flows"):
                display_df = cashflows_df.copy()
                display_df['payment_date'] = display_df['payment_date'].dt.strftime('%Y-%m-%d')
                display_df['period_start'] = display_df['period_start'].dt.strftime('%Y-%m-%d')
                
                # Format numeric columns for display
                numeric_cols = ['fixed_payment', 'floating_payment', 'net_payment', 
                               'pv_fixed', 'pv_floating', 'pv_net']
                for col in numeric_cols:
                    display_df[col] = display_df[col].apply(lambda x: f"€{x:,.2f}")
                
                rate_cols = ['ois_rate', 'discount_ois_rate']
                for col in rate_cols:
                    display_df[col] = display_df[col].apply(lambda x: f"{x*100:.4f}%")
                
                display_df['year_fraction'] = display_df['year_fraction'].apply(lambda x: f"{x:.4f}")
                display_df['discount_factor'] = display_df['discount_factor'].apply(lambda x: f"{x:.6f}")
                
                st.dataframe(display_df, use_container_width=True)
                
                # CSV Download Button
                csv_data = cashflows_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Cash Flows as CSV",
                    data=csv_data,
                    file_name=f"OIS_CashFlows_{selected_date}_{maturity_days}days.csv",
                    mime="text/csv"
                )
        else:
            st.info("Charts will appear here when data is available")
    
    # Information section
    with st.expander("About Overnight Index Swaps (OIS)"):
        if 'cashflows_df' in locals() and not cashflows_df.empty:
            st.markdown(f"""
            ### Overnight Index Swap (OIS) - OIS EUR
            
            An Overnight Index Swap exchanges fixed rate payments for floating rate payments based on overnight rates.
            
            **Current Configuration:**
            - **Payment Frequency:** {freq_label} ({1/freq_months:.1f} payments per month)
            - **Total Payments:** {len(cashflows_df)} actual payments
            - **Maturity:** {maturity_days} days ({maturity_date.strftime('%Y-%m-%d')})
            
            **Structure:**
            - **Fixed Leg:** Pay {fixed_rate*100:.3f}% fixed rate on €{notional:,}
            - **Floating Leg:** Receive compounded €STR (OIS EUR) on €{notional:,}
            
            **Key Features:**
            
            **OIS EUR (€STR):**
            - Based on Euro Short-Term Rate (€STR)
            - Overnight rate reflecting actual overnight transactions
            - Compounded daily over each payment period
            - Current rate: {ois_rate*100:.3f}%
            
            **Same Curve for Floating & Discounting:**
            - Floating leg: Based on OIS EUR curve
            - Discounting: Uses same OIS EUR curve
            - This reflects post-crisis market standards (CSA discounting)
            - OIS represents the risk-free rate for collateralized transactions
            
            **Market Context:**
            - OIS rates are typically lower than EURIBOR (credit risk premium)
            - €STR replaced EONIA as the euro overnight benchmark
            - Used as the basis for risk-free discounting in derivatives
            - Less volatile than term rates like EURIBOR
            
            **Valuation:**
            - Fixed leg: Present value of fixed payments
            - Floating leg: Present value of compounded overnight rates
            - OIS Value = PV(Floating OIS) - PV(Fixed) = €{ois_value:,.2f}
            
            **Risk Factors:**
            - **Rate Risk:** Sensitivity to overnight rate changes
            - **Curve Risk:** Changes in OIS curve shape
            - **Compounding Risk:** Daily compounding vs simple rate differences
            
            **Market Applications:**
            - **Central Bank Policy:** Reflects monetary policy stance
            - **Liquidity Management:** Banks' overnight funding costs
            - **Risk-Free Benchmarking:** Basis for derivatives discounting
            - **Curve Construction:** Foundation for other rate curves
            """)
        else:
            st.markdown("""
            ### Overnight Index Swap (OIS) - OIS EUR
            
            An Overnight Index Swap exchanges fixed rate payments for floating overnight rate payments.
            
            **Structure:**
            - **Fixed Leg:** Pay agreed fixed rate
            - **Floating Leg:** Receive compounded €STR overnight rate
            - **Discounting:** Uses OIS EUR curve (risk-free rate)
            
            Configure the parameters in the sidebar to see detailed analysis.
            
            **€STR (Euro Short-Term Rate):**
            - Official euro overnight rate since 2019
            - Based on actual overnight transactions
            - Administered by ECB
            - Foundation for euro derivatives discounting
            """)
