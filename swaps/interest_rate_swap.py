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

def calculate_irs_cashflows(notional, fixed_rate, start_date, maturity_days, freq_months, ois_df, euribor_df, use_par_rate=False):
    """Calculate IRS cash flows for fixed and floating legs"""
    
    # Calculate par rate first
    par_rate, pv_floating_total, annuity_factor = calculate_par_swap_rate(
        notional, start_date, maturity_days, freq_months, ois_df, euribor_df
    )
    
    # Use par rate if requested, otherwise use input fixed rate
    actual_fixed_rate = par_rate if use_par_rate else fixed_rate
    
    # Generate payment dates
    freq_days = int(freq_months * 30.44)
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
        
        # Fixed leg payment (using actual fixed rate)
        fixed_payment = notional * actual_fixed_rate * year_fraction
        
        # Floating leg payment (EURIBOR 6M)
        euribor_rate = interpolate_rate(euribor_df, period_start)
        floating_payment = notional * euribor_rate * year_fraction
        
        # Discount factor using OIS curve
        ois_rate = interpolate_rate(ois_df, payment_date)
        time_to_payment = (payment_date - start_date).days / 365.0
        discount_factor = np.exp(-ois_rate * time_to_payment)
        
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
            'euribor_rate': euribor_rate,
            'ois_rate': ois_rate,
            'par_rate': par_rate,  # Include par rate for reference
            'actual_fixed_rate': actual_fixed_rate,
            'days_from_valuation': (payment_date - start_date).days,
            'period_label': f"P{i+1}"  # Start from P1 instead of P0
        })
    
    return pd.DataFrame(cashflows), par_rate, pv_floating_total, annuity_factor

def calculate_par_swap_rate(notional, start_date, maturity_days, freq_months, ois_df, euribor_df):
    """Calculate the par swap rate that makes PV(Fixed) = PV(Floating)"""
    
    # Generate payment dates
    freq_days = int(freq_months * 30.44)
    total_payments = int(maturity_days / freq_days)
    
    payment_dates = [
        start_date + timedelta(days=freq_days * (i + 1))
        for i in range(total_payments)
    ]
    
    pv_floating_cashflows = 0
    pv_annuity = 0
    
    for i, payment_date in enumerate(payment_dates):
        # Period calculation
        period_start = start_date if i == 0 else payment_dates[i-1]
        period_days = (payment_date - period_start).days
        year_fraction = period_days / 360.0
        
        # Floating leg payment (EURIBOR 6M)
        euribor_rate = interpolate_rate(euribor_df, period_start)
        floating_payment = notional * euribor_rate * year_fraction
        
        # Discount factor using OIS curve
        ois_rate = interpolate_rate(ois_df, payment_date)
        time_to_payment = (payment_date - start_date).days / 365.0
        discount_factor = np.exp(-ois_rate * time_to_payment)
        
        # Accumulate PV of floating cashflows
        pv_floating_cashflows += floating_payment * discount_factor
        
        # Accumulate annuity factor (for fixed leg)
        pv_annuity += notional * year_fraction * discount_factor
    
    # Par swap rate calculation
    par_swap_rate = pv_floating_cashflows / pv_annuity if pv_annuity > 0 else 0
    
    return par_swap_rate, pv_floating_cashflows, pv_annuity

def plot_curves_comparison(ois_df, euribor_df, selected_date, maturity_date):
    """Plot OIS EUR vs EURIBOR curves for the entire contract duration"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
    
    # Filter data for the entire contract duration (valuation date to maturity)
    start_plot = selected_date - timedelta(days=30)  # Small buffer before valuation
    end_plot = maturity_date + timedelta(days=30)    # Small buffer after maturity
    
    if ois_df is not None:
        ois_filtered = ois_df[(ois_df['date'] >= start_plot) & (ois_df['date'] <= end_plot)]
        if not ois_filtered.empty:
            ax1.plot(ois_filtered['date'], ois_filtered['rate'], 
                    label='OIS EUR', color='blue', linewidth=2)
    
    if euribor_df is not None:
        euribor_filtered = euribor_df[(euribor_df['date'] >= start_plot) & (euribor_df['date'] <= end_plot)]
        if not euribor_filtered.empty:
            ax1.plot(euribor_filtered['date'], euribor_filtered['rate'], 
                    label='EURIBOR 6M', color='red', linewidth=2)
    
    # Mark valuation date and maturity date
    ax1.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7, 
                label=f'Valuation: {selected_date.strftime("%Y-%m-%d")}')

    
    ax1.set_title('Interest Rate Curves - Contract Duration')
    ax1.set_ylabel('Rate (%)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Fixed spread plot for contract duration
    if ois_df is not None and euribor_df is not None:
        ois_display = ois_df[(ois_df['date'] >= start_plot) & (ois_df['date'] <= end_plot)].copy()
        euribor_display = euribor_df[(euribor_df['date'] >= start_plot) & (euribor_df['date'] <= end_plot)].copy()
        
        if not ois_display.empty and not euribor_display.empty:
            ois_display = ois_display.sort_values('date')
            euribor_display = euribor_display.sort_values('date')
            
            merged_df = pd.merge(ois_display, euribor_display, on='date', how='outer', suffixes=('_ois', '_euribor'))
            merged_df = merged_df.sort_values('date')
            
            merged_df['rate_ois'] = merged_df['rate_ois'].fillna(method='ffill').fillna(method='bfill')
            merged_df['rate_euribor'] = merged_df['rate_euribor'].fillna(method='ffill').fillna(method='bfill')
            
            merged_df = merged_df.dropna(subset=['rate_ois', 'rate_euribor'])
            
            if not merged_df.empty:
                spread_bps = merged_df['rate_euribor'] - merged_df['rate_ois']
                
                ax2.plot(merged_df['date'], spread_bps, 
                        color='purple', linewidth=2, label='EURIBOR - OIS Spread (bps)')
                ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
                
                mean_spread = spread_bps.mean()
                ax2.axhline(y=mean_spread, color='orange', linestyle=':', alpha=0.7, 
                           label=f'Mean: {mean_spread:.2f} bps')
            else:
                ax2.text(0.5, 0.5, 'No overlapping data for spread calculation', 
                        ha='center', va='center', transform=ax2.transAxes, 
                        fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        else:
            ax2.text(0.5, 0.5, 'Insufficient data in contract duration', 
                    ha='center', va='center', transform=ax2.transAxes, 
                    fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    else:
        ax2.text(0.5, 0.5, 'Missing curve data for spread calculation', 
                ha='center', va='center', transform=ax2.transAxes, 
                fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="red", alpha=0.7))
    
    # Mark contract dates on spread chart too
    ax2.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
    ax2.axvline(x=maturity_date, color='orange', linestyle='--', alpha=0.7)
    ax2.set_title('EURIBOR - OIS Spread (Contract Duration)')
    ax2.set_ylabel('Spread (bps)')
    ax2.set_xlabel('Date')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_cashflow_analysis(cashflows_df):
    """Plot cash flow analysis"""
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
            width, alpha=0.7, label='Floating Leg', color='red')
    ax1.set_title('Cash Flows by Payment Date')
    ax1.set_ylabel('Cash Flow (€)')
    ax1.set_xlabel('Payment Period')
    ax1.set_xticks(x_pos[::max(1, len(x_pos)//5)])  # Show fewer labels if many payments
    ax1.set_xticklabels([f"P{i+1}" for i in x_pos[::max(1, len(x_pos)//5)]], rotation=45)
    ax1.legend(loc='lower right')  # Move legend to bottom right
    ax1.grid(True, alpha=0.3)
    
    # Net cash flows
    net_payments = cashflows_df['net_payment'].values
    colors = ['green' if x > 0 else 'red' for x in net_payments]
    ax2.bar(x_pos, net_payments, color=colors, alpha=0.7)
    ax2.set_title('Net Cash Flows (Floating - Fixed)')
    ax2.set_ylabel('Net Cash Flow (€)')
    ax2.set_xlabel('Payment Period')
    ax2.set_xticks(x_pos[::max(1, len(x_pos)//5)])
    ax2.set_xticklabels([f"P{i+1}" for i in x_pos[::max(1, len(x_pos)//5)]], rotation=45)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.grid(True, alpha=0.3)
    
    # Rate evolution
    ax3.plot(x_pos, cashflows_df['euribor_rate'] * 100, 
             'o-', label='EURIBOR 6M (%)', color='red', linewidth=2, markersize=3)
    ax3.plot(x_pos, cashflows_df['ois_rate'] * 100, 
             'o-', label='OIS EUR (%)', color='blue', linewidth=2, markersize=3)
    ax3.set_title('Rate Evolution')
    ax3.set_ylabel('Rate (%)')
    ax3.set_xlabel('Payment Period')
    ax3.set_xticks(x_pos[::max(1, len(x_pos)//5)])
    ax3.set_xticklabels([f"P{i+1}" for i in x_pos[::max(1, len(x_pos)//5)]], rotation=45)
    ax3.legend(loc='lower right')  # Move legend to bottom right
    ax3.grid(True, alpha=0.3)
    
    # Empty plot for layout balance
    ax4.axis('off')
    
    plt.tight_layout()
    return fig

def run():
    st.header("Interest Rate Swap (IRS)")
    
    # Load market data - Updated to use EURIBOR 6M
    ois_df = load_curve_data("eur/ois_eur.csv")
    euribor_df = load_curve_data("eur/euribor_6m.csv")
    
    # Swap direction toggle - placed at header level
    col_title, col_toggle = st.columns([3, 1])
    with col_title:
        pass  # Keep title space
    with col_toggle:
        swap_direction = st.toggle("Reverse Legs", value=False, help="Switch floating and fixed leg positions")
    
    # Update subtitle based on direction
    if swap_direction:
        st.subheader("EURIBOR 6M vs OIS EUR")
    else:
        st.subheader("OIS EUR vs EURIBOR 6M")
    
    # Sidebar parameters
    with st.sidebar:
        st.header("IRS Parameters")
        
        # Contract details
        notional = st.number_input("Notional (€)", value=1_000_000, step=100_000)
        
        # Rate input method
        rate_method = st.radio("Rate Method", ["Manual Fixed Rate", "Par Swap Rate (Zero NPV)"])
        
        # Fixed Rate input - positioned right after Rate Method
        if rate_method == "Manual Fixed Rate":
            fixed_rate = st.number_input("Fixed Rate (%)", value=3.0, step=0.01) / 100
            use_par_rate = False
        else:
            # For par rate, we'll show a placeholder that gets updated later
            fixed_rate_placeholder = st.empty()
            use_par_rate = True
            fixed_rate = 0.03  # Temporary value, will be updated
        
        # Maturity in days
        maturity_days = st.number_input("Maturity (Days)", value=180, min_value=7, max_value=10950, step=1)
        
        # Modified frequency - monthly based
        freq_options = {
            "Once per Month": 1,
            "Twice per Month": 0.5,
            "4 times per Month": 0.25,
            "1 per day": 1/30.44  # Daily frequency (1/30.44 months per day)
        }
        freq_label = st.selectbox("Payment Frequency", list(freq_options.keys()))
        freq_months = freq_options[freq_label]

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
        
        # Update par rate display if Par Swap Rate is selected
        if rate_method == "Par Swap Rate (Zero NPV)" and ois_df is not None and euribor_df is not None:
            # Calculate par rate with current parameters
            calculated_par_rate, _, _ = calculate_par_swap_rate(
                notional, selected_datetime, maturity_days, freq_months, ois_df, euribor_df
            )
            
            # Update the placeholder with the calculated par rate
            with fixed_rate_placeholder.container():
                st.number_input("Fixed Rate (%)", 
                               value=calculated_par_rate*100, 
                               step=0.01, 
                               disabled=True, 
                               key="par_rate_display",
                               help="Automatically calculated par rate for zero NPV")
            fixed_rate = calculated_par_rate
            
        # Calculate maturity date and check against curve coverage
        maturity_date = selected_datetime + timedelta(days=maturity_days)
        
        # Maturity validation warnings
        if ois_df is not None and euribor_df is not None:
            ois_max_date = ois_df['date'].max()
            euribor_max_date = euribor_df['date'].max()
            curve_max_date = min(ois_max_date, euribor_max_date)
            
            if maturity_date > curve_max_date:
                days_beyond = (maturity_date - curve_max_date).days
                extrapolated_rate_ois = ois_df['rate'].iloc[-1]
                extrapolated_rate_euribor = euribor_df['rate'].iloc[-1]
                
                st.warning(f"⚠️ **Extrapolation Required**: Contract extends {days_beyond} days beyond available data ({curve_max_date.strftime('%Y-%m-%d')})")
                st.info(f"📊 **Extrapolated Values**: OIS EUR = {extrapolated_rate_ois:.3f}%, EURIBOR 6M = {extrapolated_rate_euribor:.3f}% (constant from last available data)")
                
            # Additional info about curve coverage
            days_beyond = (maturity_date - curve_max_date).days
            if days_beyond > 0:
                coverage_pct = ((maturity_days - days_beyond) / maturity_days) * 100
                st.info(f"📈 **Data Coverage**: {coverage_pct:.1f}% of contract duration has actual market data")

    # Main content layout
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("Market Rates & Valuation")
        
        if ois_df is not None and euribor_df is not None:
            # Get rates for selected date
            ois_rate = interpolate_rate(ois_df, selected_datetime)
            euribor_rate = interpolate_rate(euribor_df, selected_datetime)
            spread = euribor_rate - ois_rate
            
            # Calculate IRS with par rate information
            cashflows_df, par_rate, pv_floating_total, annuity_factor = calculate_irs_cashflows(
                notional, fixed_rate, selected_datetime, maturity_days, freq_months, 
                ois_df, euribor_df, use_par_rate
            )
            
            # Display current market rates and par rate
            market_col1, market_col2, market_col3 = st.columns(3)
            with market_col1:
                st.metric("OIS EUR Rate", f"{ois_rate*100:.3f}%")
            with market_col2:
                st.metric("EURIBOR 6M Rate", f"{euribor_rate*100:.3f}%")
            with market_col3:
                st.metric("Par Swap Rate", f"{par_rate*100:.4f}%", "Zero NPV Rate")
            
            # Show rate differential analysis
            if not use_par_rate:
                rate_diff_bps = (fixed_rate - par_rate) * 10000
                if rate_diff_bps > 5:
                    rate_status = "Above Par (Receiver pays premium)"
                elif rate_diff_bps < -5:
                    rate_status = "Below Par (Payer pays premium)"
                else:
                    rate_status = "Near Par (Fair value)"
                
                st.info(f"💡 **Rate Analysis**: Fixed rate ({fixed_rate*100:.3f}%) vs Par rate ({par_rate*100:.4f}%) = {rate_diff_bps:+.1f} bps. {rate_status}")
            
            # IRS valuation
            if not cashflows_df.empty:
                total_pv_fixed = cashflows_df['pv_fixed'].sum()
                total_pv_floating = cashflows_df['pv_floating'].sum()
                
                # Reverse calculation if swap direction is reversed
                if swap_direction:
                    irs_value = total_pv_fixed - total_pv_floating  # Pay floating, receive fixed
                else:
                    irs_value = total_pv_floating - total_pv_fixed  # Receive floating, pay fixed
                
                st.subheader("IRS Valuation")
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
                    if use_par_rate:
                        st.metric("IRS Value (NPV)", f"{irs_value:,.2f} €", "Zero by design")
                    else:
                        if irs_value > 0:
                            st.metric("IRS Value (NPV)", f"{irs_value:,.2f} €", "Positive (Gain)")
                        else:
                            st.metric("IRS Value (NPV)", f"{irs_value:,.2f} €", "Negative (Loss)")
                
                # Contract Summary
                st.subheader("Contract Summary")
                actual_rate = cashflows_df['actual_fixed_rate'].iloc[0] if not cashflows_df.empty else fixed_rate
                summary_col1, summary_col2 = st.columns(2)
                with summary_col1:
                    st.write(f"**Notional:** €{notional:,}")
                    st.write(f"**Fixed Rate:** {actual_rate*100:.4f}%")
                    st.write(f"**Maturity:** {maturity_days} days ({maturity_days/365:.2f} years)")
                    st.write(f"**Maturity Date:** {maturity_date.strftime('%Y-%m-%d')}")
                with summary_col2:
                    st.write(f"**Payment Frequency:** {freq_label}")
                    st.write(f"**Total Payments:** {len(cashflows_df)}")
                    st.write(f"**Valuation Date:** {selected_date}")
                    st.write(f"**Rate Method:** {rate_method}")
                
                # Simple validation info - just show first payment
                if len(cashflows_df) > 0:
                    first_payment_date = cashflows_df.iloc[0]['payment_date']
                    days_to_first_payment = cashflows_df.iloc[0]['days_from_valuation']
                    st.info(f"🔍 Premier paiement: {first_payment_date.strftime('%Y-%m-%d')} ({days_to_first_payment} jours après valorisation)")
                
            else:
                st.error("Cannot calculate cash flows")
        
        else:
            st.error("Cannot perform calculations without market data")
    
    with col2:
        # Market Analysis
        if ois_df is not None and euribor_df is not None:
            fig_curves = plot_curves_comparison(ois_df, euribor_df, selected_datetime, maturity_date)
            st.pyplot(fig_curves)
        
        # Cash Flow Analysis
        if ois_df is not None and euribor_df is not None and 'cashflows_df' in locals() and not cashflows_df.empty:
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
                display_formatted_df = display_df.copy()
                for col in numeric_cols:
                    display_formatted_df[col] = display_formatted_df[col].apply(lambda x: f"€{x:,.2f}")
                
                rate_cols = ['euribor_rate', 'ois_rate', 'par_rate', 'actual_fixed_rate']
                for col in rate_cols:
                    if col in display_df.columns:
                        display_formatted_df[col] = display_formatted_df[col].apply(lambda x: f"{x*100:.4f}%")
                
                display_formatted_df['year_fraction'] = display_formatted_df['year_fraction'].apply(lambda x: f"{x:.4f}")
                display_formatted_df['discount_factor'] = display_formatted_df['discount_factor'].apply(lambda x: f"{x:.6f}")
                
                # Add period label column
                display_formatted_df['period'] = display_df['period_label']
                
                # Add timing column
                display_formatted_df['timing'] = display_df.apply(
                    lambda row: f"J+{row['days_from_valuation']}", axis=1
                )
                
                st.dataframe(display_formatted_df, use_container_width=True)
                
                # CSV Download Button
                csv_data = display_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Cash Flows as CSV",
                    data=csv_data,
                    file_name=f"IRS_CashFlows_{selected_date}_{maturity_days}days.csv",
                    mime="text/csv",
                    help="Download the detailed cash flows table as CSV file for Excel analysis"
                )
        else:
            st.info("Charts will appear here when data is available")
    
    # Information section
    with st.expander("About Interest Rate Swaps"):
        st.markdown(f"""
        ### Interest Rate Swap (IRS) - Par Rate Calculation
        
        An Interest Rate Swap exchanges fixed for floating rate payments. The **par swap rate** ensures zero net present value at initiation.
        
        **Par Rate Formula:**
        
        The par swap rate is calculated as:
        
        $$\\text{{Fixed Rate}}^{{\\text{{par}}}} = \\frac{{\\sum_i \\left( \\text{{Floating Cash Flow}}_i \\times \\text{{DF}}_i \right)}}{{\\sum_i \\left( \\text{{Notional}} \\times \\text{{Year Fraction}}_i \\times \\text{{DF}}_i \right)}}$$
        
        **Key Principle:**
        
        $$\\boxed{{\\text{{PV}}_{{\\text{{Fixed Leg}}}} = \\text{{PV}}_{{\\text{{Floating Leg}}}}}}$$
        
        This ensures the swap has **zero net present value (NPV = 0)** at initiation.
        
        **Components:**
        
        **Numerator (PV of Floating Leg):**
        - Sum of all expected floating payments discounted to present value
        - Based on EURIBOR 6M forward rates
        - Represents the market's expectation of floating rate evolution
        
        **Denominator (Annuity Factor):**
        - Sum of discount factors weighted by notional and year fractions
        - Represents the present value of €1 paid at each payment date
        - Used to convert the PV of floating payments to a fixed rate
        
        **Rate Methods:**
        
        **Par Swap Rate (Zero NPV):**
        - Calculated rate that makes both legs equal in value
        - No upfront payment required
        - Market standard for new swap transactions
        
        **Manual Fixed Rate:**
        - User-specified fixed rate
        - May result in positive or negative NPV
        - Used for off-market swaps or valuation analysis
        
        **Market Applications:**
        
        **Risk Management:**
        - Convert floating rate debt to fixed rate
        - Hedge interest rate exposure
        - Asset-liability duration matching
        
        **Trading:**
        - Express views on interest rate direction
        - Arbitrage between different rate curves
        - Portfolio yield enhancement
        
        **Key Insights:**
        - Par rate reflects market consensus on future rate path
        - Higher par rate indicates market expects rising rates
        - Spread to risk-free rate (OIS) captures credit risk premium
        """)