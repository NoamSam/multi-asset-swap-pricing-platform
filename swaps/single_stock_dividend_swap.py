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
        return 0.03
    
    target_date = pd.to_datetime(target_date)
    
    if target_date <= df['date'].iloc[0]:
        return df['rate'].iloc[0] / 100
    
    if target_date >= df['date'].iloc[-1]:
        return df['rate'].iloc[-1] / 100
    
    idx = df['date'].searchsorted(target_date)
    if idx == 0:
        return df['rate'].iloc[0] / 100
    
    date1, rate1 = df['date'].iloc[idx-1], df['rate'].iloc[idx-1]
    date2, rate2 = df['date'].iloc[idx], df['rate'].iloc[idx]
    
    weight = (target_date - date1) / (date2 - date1)
    interpolated_rate = rate1 + weight * (rate2 - rate1)
    
    return interpolated_rate / 100

def generate_dividend_schedule(start_date, maturity_days, dividend_frequency, annual_dividend):
    """Generate expected dividend payment schedule"""
    dividend_dates = []
    
    if dividend_frequency == "Quarterly":
        months_interval = 3
    elif dividend_frequency == "Semi-annually":
        months_interval = 6
    elif dividend_frequency == "Annually":
        months_interval = 12
    elif dividend_frequency == "Monthly":
        months_interval = 1
    else:  # Custom
        months_interval = 3  # Default to quarterly
    
    # Calculate dividend per payment
    payments_per_year = 12 / months_interval
    dividend_per_payment = annual_dividend / payments_per_year
    
    # Generate dividend dates
    current_date = start_date
    while (current_date - start_date).days < maturity_days:
        next_dividend_date = current_date + timedelta(days=int(months_interval * 30.44))
        if (next_dividend_date - start_date).days <= maturity_days:
            dividend_dates.append({
                'ex_dividend_date': next_dividend_date,
                'payment_date': next_dividend_date + timedelta(days=2),  # T+2 settlement
                'expected_dividend': dividend_per_payment,
                'period_label': f"Div{len(dividend_dates)+1}"
            })
        current_date = next_dividend_date
    
    return dividend_dates

def calculate_dividend_swap_cashflows(notional_shares, annual_dividend, dividend_frequency, fixed_dividend_rate, 
                                    start_date, maturity_days, zero_coupon_df):
    """Calculate Single-Stock Dividend Swap cash flows"""
    
    # Generate dividend schedule
    dividend_schedule = generate_dividend_schedule(start_date, maturity_days, dividend_frequency, annual_dividend)
    
    cashflows = []
    
    for i, div_info in enumerate(dividend_schedule):
        payment_date = div_info['payment_date']
        expected_dividend = div_info['expected_dividend']
        
        # Floating leg: Expected dividend payment
        floating_dividend_payment = notional_shares * expected_dividend
        
        # Fixed leg: Fixed dividend rate payment (annualized, prorated)
        days_in_period = 365 / (12 / (3 if dividend_frequency == "Quarterly" else 
                                     6 if dividend_frequency == "Semi-annually" else 
                                     12 if dividend_frequency == "Annually" else 1))
        year_fraction = days_in_period / 365.0
        fixed_dividend_payment = notional_shares * annual_dividend * fixed_dividend_rate * year_fraction
        
        # Net payment (Receive floating dividends, Pay fixed)
        net_payment = floating_dividend_payment - fixed_dividend_payment
        
        # Discount factor using zero-coupon curve
        zc_rate = interpolate_rate(zero_coupon_df, payment_date)
        time_to_payment = (payment_date - start_date).days / 365.0
        discount_factor = np.exp(-zc_rate * time_to_payment)
        
        # Dividend yield calculations
        dividend_yield = expected_dividend / 100  # Assuming stock price of 100 for yield calculation
        implied_dividend_yield = fixed_dividend_rate
        
        cashflows.append({
            'ex_dividend_date': div_info['ex_dividend_date'],
            'payment_date': payment_date,
            'expected_dividend_per_share': expected_dividend,
            'fixed_dividend_per_share': annual_dividend * fixed_dividend_rate * year_fraction,
            'floating_dividend_payment': floating_dividend_payment,
            'fixed_dividend_payment': fixed_dividend_payment,
            'net_payment': net_payment,
            'discount_factor': discount_factor,
            'zero_coupon_rate': zc_rate,
            'pv_floating_dividend': floating_dividend_payment * discount_factor,
            'pv_fixed_dividend': fixed_dividend_payment * discount_factor,
            'pv_net': net_payment * discount_factor,
            'dividend_yield': dividend_yield,
            'implied_dividend_yield': implied_dividend_yield,
            'dividend_growth_rate': 0.02,  # Assumed 2% growth
            'days_from_valuation': (payment_date - start_date).days,
            'period_label': div_info['period_label'],
            'year_fraction': year_fraction
        })
    
    return pd.DataFrame(cashflows)

def plot_dividend_analysis(zero_coupon_df, selected_date, dividend_schedule, annual_dividend):
    """Plot dividend swap analysis charts"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # Zero-coupon curve
    if zero_coupon_df is not None:
        start_plot = selected_date - timedelta(days=30)
        end_plot = selected_date + timedelta(days=365)
        
        zc_filtered = zero_coupon_df[(zero_coupon_df['date'] >= start_plot) & (zero_coupon_df['date'] <= end_plot)]
        
        if not zc_filtered.empty:
            ax1.plot(zc_filtered['date'], zc_filtered['rate'], 
                    label='Zero-Coupon Rate (%)', color='blue', linewidth=2)
            ax1.axvline(x=selected_date, color='red', linestyle='--', alpha=0.7)
            ax1.set_title('Zero-Coupon Curve (Local Currency)')
            ax1.set_ylabel('Rate (%)')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
    
    # Dividend schedule
    if dividend_schedule:
        dividend_dates = [div['payment_date'] for div in dividend_schedule]
        dividend_amounts = [div['expected_dividend'] for div in dividend_schedule]
        
        ax2.bar(range(len(dividend_dates)), dividend_amounts, 
                color='green', alpha=0.7, label='Expected Dividend per Share')
        ax2.set_title('Expected Dividend Schedule')
        ax2.set_ylabel('Dividend per Share (€)')
        ax2.set_xlabel('Dividend Payment')
        ax2.set_xticks(range(len(dividend_dates)))
        ax2.set_xticklabels([f"Div{i+1}" for i in range(len(dividend_dates))], rotation=45)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, amount in enumerate(dividend_amounts):
            ax2.text(i, amount + max(dividend_amounts) * 0.01, f'{amount:.3f}€', 
                    ha='center', va='bottom')
    
    # Dividend yield analysis
    if dividend_schedule:
        cumulative_dividend = np.cumsum(dividend_amounts)
        periods = range(1, len(dividend_amounts) + 1)
        
        ax3.plot(periods, cumulative_dividend, 
                'o-', color='green', linewidth=2, label='Cumulative Dividends')
        ax3.set_title('Cumulative Dividend per Share')
        ax3.set_ylabel('Cumulative Dividend (€)')
        ax3.set_xlabel('Payment Period')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Add total annual dividend line
        ax3.axhline(y=annual_dividend, color='orange', linestyle=':', alpha=0.7, 
                   label=f'Annual Dividend: {annual_dividend:.3f}€')
        ax3.legend()
    
    # Dividend vs discount rate comparison
    if zero_coupon_df is not None and dividend_schedule:
        # Calculate average rates
        avg_zc_rate = interpolate_rate(zero_coupon_df, selected_date) * 100
        avg_dividend_yield = (annual_dividend / 100) * 100  # Assuming €100 stock price
        
        categories = ['Zero-Coupon Rate', 'Dividend Yield']
        rates = [avg_zc_rate, avg_dividend_yield]
        colors = ['blue', 'green']
        
        bars = ax4.bar(categories, rates, color=colors, alpha=0.7)
        ax4.set_title('Rate Comparison')
        ax4.set_ylabel('Rate (%)')
        
        # Add value labels
        for bar, rate in zip(bars, rates):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{rate:.2f}%', ha='center', va='bottom')
        
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_cashflow_analysis(cashflows_df):
    """Plot dividend swap cash flow analysis"""
    if cashflows_df.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, 'No cash flow data available', 
                ha='center', va='center', transform=ax.transAxes, fontsize=16)
        return fig
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 6))
    
    # Cash flows by component
    width = 0.35
    x_pos = np.arange(len(cashflows_df))
    
    ax1.bar(x_pos - width/2, cashflows_df['floating_dividend_payment'], 
            width, alpha=0.7, label='Expected Dividends', color='green')
    ax1.bar(x_pos + width/2, cashflows_df['fixed_dividend_payment'], 
            width, alpha=0.7, label='Fixed Payments', color='blue')
    ax1.set_title('Cash Flow Components')
    ax1.set_ylabel('Cash Flow (€)')
    ax1.set_xlabel('Payment')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"Div{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Net cash flows
    net_payments = cashflows_df['net_payment'].values
    colors = ['green' if x > 0 else 'red' for x in net_payments]
    ax2.bar(x_pos, net_payments, color=colors, alpha=0.7)
    ax2.set_title('Net Cash Flows (Floating - Fixed)')
    ax2.set_ylabel('Net Cash Flow (€)')
    ax2.set_xlabel('Payment')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"Div{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.grid(True, alpha=0.3)
    
    # Dividend per share evolution
    ax3.plot(x_pos, cashflows_df['expected_dividend_per_share'], 
             'o-', label='Expected Div/Share', color='green', linewidth=2, markersize=4)
    ax3.plot(x_pos, cashflows_df['fixed_dividend_per_share'], 
             's-', label='Fixed Div/Share', color='blue', linewidth=2, markersize=4)
    ax3.set_title('Dividend per Share')
    ax3.set_ylabel('Dividend per Share (€)')
    ax3.set_xlabel('Payment')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"Div{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Zero-coupon rates evolution
    ax4.plot(x_pos, cashflows_df['zero_coupon_rate'] * 100, 
             '^-', label='Zero-Coupon Rate (%)', color='blue', linewidth=2, markersize=4)
    ax4.set_title('Zero-Coupon Rate Evolution')
    ax4.set_ylabel('Rate (%)')
    ax4.set_xlabel('Payment')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f"Div{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def run():
    st.header("Single-Stock Dividend Swap")
    st.subheader("Expected Stock Dividends vs Zero-Coupon Rate")
    
    # Load market data
    zero_coupon_df = load_curve_data("eur/ois_eur.csv")  # Using OIS as zero-coupon proxy
    
    # Sidebar parameters
    with st.sidebar:
        st.header("Dividend Swap Parameters")
        
        # Stock details
        st.subheader("Stock Information")
        stock_symbol = st.text_input("Stock Symbol", value="COMPANY.PA")
        notional_shares = st.number_input("Number of Shares", value=10000, step=1000)
        
        # Rate input method
        rate_method = st.radio("Rate Method", ["Manual Fixed Rate", "Par Swap Rate (Zero NPV)"])
        
        # Dividend parameters - positioned after rate method
        st.subheader("Dividend Structure")
        annual_dividend = st.number_input("Expected Annual Dividend per Share (€)", value=2.50, step=0.01)
        
        if rate_method == "Manual Fixed Rate":
            fixed_dividend_rate = st.number_input("Fixed Dividend Rate (% of annual)", value=1.0, step=0.01) / 100
        else:
            # For par rate, show disabled field
            st.number_input("Fixed Dividend Rate (% of annual)", value=1.0, step=0.01, disabled=True,
                           help="Par dividend rate calculation not yet implemented")
            fixed_dividend_rate = 0.01
        
        dividend_frequency = st.selectbox("Dividend Frequency", [
            "Quarterly",
            "Semi-annually", 
            "Annually",
            "Monthly"
        ])
        
        # Maturity options
        st.subheader("Maturity Options")
        maturity_options = {
            "6 Months": 180,
            "1 Year (Standard)": 365,
            "18 Months": 545,
            "2 Years": 730,
            "3 Years": 1095,
            "Custom (Days)": 0
        }
        
        maturity_choice = st.selectbox("Select Maturity", list(maturity_options.keys()), index=1)
        
        if maturity_choice == "Custom (Days)":
            maturity_days = st.number_input("Custom Maturity (Days)", value=365, min_value=90, max_value=1825, step=1)
        else:
            maturity_days = maturity_options[maturity_choice]
        
        st.markdown("---")
        
        # Date selection
        st.subheader("Valuation Date")
        if zero_coupon_df is not None:
            min_date = zero_coupon_df['date'].min().date()
            max_date = zero_coupon_df['date'].max().date()
            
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
        if zero_coupon_df is not None:
            st.success(f"✅ Zero-Coupon Curve: {len(zero_coupon_df)} points")
        else:
            st.error("❌ Zero-coupon curve data not available")

    # Main content layout
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("Dividend Swap Analysis")
        
        if zero_coupon_df is not None:
            # Get current rates
            zc_rate = interpolate_rate(zero_coupon_df, selected_datetime)
            
            # Generate dividend schedule
            dividend_schedule = generate_dividend_schedule(selected_datetime, maturity_days, dividend_frequency, annual_dividend)
            
            # Create metrics
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric("Zero-Coupon Rate", f"{zc_rate*100:.3f}%")
            with metric_col2:
                st.metric("Annual Dividend/Share", f"€{annual_dividend:.3f}")
            with metric_col3:
                total_expected_dividends = sum([div['expected_dividend'] for div in dividend_schedule])
                st.metric("Total Expected Dividends", f"€{total_expected_dividends:.3f}")
            
            # Swap structure
            st.subheader("Swap Structure")
            structure_col1, structure_col2, structure_col3 = st.columns(3)
            with structure_col1:
                st.metric("Stock Symbol", stock_symbol)
            with structure_col2:
                st.metric("Number of Shares", f"{notional_shares:,}")
            with structure_col3:
                st.metric("Fixed Rate", f"{fixed_dividend_rate*100:.2f}%")
            
            # Calculate cash flows
            cashflows_df = calculate_dividend_swap_cashflows(
                notional_shares, annual_dividend, dividend_frequency, fixed_dividend_rate,
                selected_datetime, maturity_days, zero_coupon_df
            )
            
            # Dividend Swap valuation
            if not cashflows_df.empty:
                total_pv_floating = cashflows_df['pv_floating_dividend'].sum()
                total_pv_fixed = cashflows_df['pv_fixed_dividend'].sum()
                dividend_swap_value = total_pv_floating - total_pv_fixed
                
                st.subheader("Dividend Swap Valuation")
                val_col1, val_col2, val_col3 = st.columns(3)
                with val_col1:
                    st.metric("PV Expected Dividends", f"{total_pv_floating:,.2f} €")
                with val_col2:
                    st.metric("PV Fixed Payments", f"{total_pv_fixed:,.2f} €")
                with val_col3:
                    if dividend_swap_value > 0:
                        st.metric("Swap Value", f"{dividend_swap_value:,.2f} €", "Positive (Gain)")
                    else:
                        st.metric("Swap Value", f"{dividend_swap_value:,.2f} €", "Negative (Loss)")
                
                # Transaction Summary
                st.subheader("Transaction Summary")
                summary_col1, summary_col2 = st.columns(2)
                with summary_col1:
                    st.write("**Floating Leg (Receive):**")
                    st.write(f"• Stock: {stock_symbol}")
                    st.write(f"• Shares: {notional_shares:,}")
                    st.write(f"• Expected dividends: Market-based")
                    st.write(f"• Frequency: {dividend_frequency}")
                with summary_col2:
                    st.write("**Fixed Leg (Pay):**")
                    st.write(f"• Fixed rate: {fixed_dividend_rate*100:.2f}% of annual")
                    st.write(f"• Annual dividend base: €{annual_dividend:.3f}")
                    st.write(f"• Discount rate: Zero-coupon curve")
                
                # Dividend Schedule
                st.subheader("Dividend Payment Schedule")
                if len(dividend_schedule) > 0:
                    schedule_df = pd.DataFrame(dividend_schedule)
                    schedule_display = schedule_df.copy()
                    schedule_display['ex_dividend_date'] = schedule_display['ex_dividend_date'].dt.strftime('%Y-%m-%d')
                    schedule_display['payment_date'] = schedule_display['payment_date'].dt.strftime('%Y-%m-%d')
                    schedule_display['expected_dividend'] = schedule_display['expected_dividend'].apply(lambda x: f"€{x:.3f}")
                    
                    st.dataframe(schedule_display, use_container_width=True)
                    
                    st.info(f"📅 **Total Dividend Payments**: {len(dividend_schedule)} payments over {maturity_days} days")
                
                # Risk Analysis
                st.subheader("Risk Analysis")
                avg_dividend_per_period = total_expected_dividends / len(dividend_schedule) if len(dividend_schedule) > 0 else 0
                dividend_volatility = 0.15  # Assumed 15% volatility
                
                risk_col1, risk_col2 = st.columns(2)
                with risk_col1:
                    st.metric("Avg Dividend/Period", f"€{avg_dividend_per_period:.3f}")
                    st.metric("Estimated Volatility", f"{dividend_volatility*100:.1f}%")
                with risk_col2:
                    value_at_risk = dividend_swap_value * dividend_volatility
                    st.metric("Value at Risk (1σ)", f"€{abs(value_at_risk):,.2f}")
                    
                    if dividend_swap_value > 0:
                        st.success("✅ **Position**: Long dividend expectations")
                    else:
                        st.warning("⚠️ **Position**: Short dividend expectations")
                
            else:
                st.error("Cannot calculate cash flows")
        
        else:
            st.error("Cannot perform calculations without zero-coupon curve data")
    
    with col2:
        # Charts and analysis
        if zero_coupon_df is not None:
            # Generate dividend schedule for charts
            dividend_schedule = generate_dividend_schedule(selected_datetime, maturity_days, dividend_frequency, annual_dividend)
            
            # Dividend analysis charts
            fig_dividend = plot_dividend_analysis(zero_coupon_df, selected_datetime, dividend_schedule, annual_dividend)
            st.pyplot(fig_dividend)
            
            # Cash flow analysis
            if 'cashflows_df' in locals() and not cashflows_df.empty:
                fig_cashflows = plot_cashflow_analysis(cashflows_df)
                st.pyplot(fig_cashflows)
                
                # Cash flows table
                with st.expander("Detailed Cash Flows"):
                    display_df = cashflows_df.copy()
                    display_df['ex_dividend_date'] = display_df['ex_dividend_date'].dt.strftime('%Y-%m-%d')
                    display_df['payment_date'] = display_df['payment_date'].dt.strftime('%Y-%m-%d')
                    
                    # Format numeric columns
                    numeric_cols = ['floating_dividend_payment', 'fixed_dividend_payment', 'net_payment', 
                                   'pv_floating_dividend', 'pv_fixed_dividend', 'pv_net']
                    for col in numeric_cols:
                        display_df[col] = display_df[col].apply(lambda x: f"€{x:,.2f}")
                    
                    display_df['expected_dividend_per_share'] = display_df['expected_dividend_per_share'].apply(lambda x: f"€{x:.3f}")
                    display_df['fixed_dividend_per_share'] = display_df['fixed_dividend_per_share'].apply(lambda x: f"€{x:.3f}")
                    display_df['zero_coupon_rate'] = display_df['zero_coupon_rate'].apply(lambda x: f"{x*100:.4f}%")
                    display_df['dividend_yield'] = display_df['dividend_yield'].apply(lambda x: f"{x*100:.2f}%")
                    
                    st.dataframe(display_df, use_container_width=True)
                    
                    # CSV Download
                    csv_data = cashflows_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Cash Flows as CSV",
                        data=csv_data,
                        file_name=f"DividendSwap_{stock_symbol}_{selected_date}_{maturity_days}days.csv",
                        mime="text/csv"
                    )
        else:
            st.info("Charts will appear when market data is available")
    
    # Information section
    with st.expander("About Single-Stock Dividend Swaps"):
        st.markdown("""
        ### Single-Stock Dividend Swap
        
        A Single-Stock Dividend Swap provides exposure to the dividend payments of a specific stock without owning the shares.
        
        **Structure:**
        - **Floating Leg:** Receive actual dividend payments from the stock
        - **Fixed Leg:** Pay fixed rate based on expected annual dividends
        - **Settlement:** Cash settlement based on dividend announcements
        - **Reference:** Individual stock dividend schedule
        
        **Key Features:**
        
        **Dividend Exposure:**
        - Pure dividend income exposure
        - No stock price risk
        - Leveraged dividend strategy
        
        **Zero-Coupon Discounting:**
        - All cash flows discounted at risk-free rate
        - Local currency zero-coupon curve
        - No credit risk in discounting
        
        **Market Applications:**
        
        **Income Strategies:**
        - Enhance dividend income without stock ownership
        - Express views on dividend policy changes
        - Hedge dividend risk in equity portfolios
        
        **Arbitrage:**
        - Exploit differences between expected and implied dividends
        - Calendar spread strategies across dividend dates
        - Relative value between stocks
        
        **Risk Management:**
        - Hedge dividend exposure in equity positions
        - Separate dividend risk from price risk
        - Portfolio income management
        
        **Risk Factors:**
        - **Dividend Risk:** Company may cut or eliminate dividends
        - **Timing Risk:** Dividend payment dates may change
        - **Currency Risk:** If stock pays in foreign currency
        - **Credit Risk:** Counterparty default risk
        
        **Valuation Methodology:**
        - Project expected dividend payments
        - Discount using zero-coupon curve
        - Compare to fixed leg payments
        - Calculate net present value
        
        **Key Considerations:**
        - **Ex-Dividend Dates:** Important for settlement timing
        - **Special Dividends:** May or may not be included
        - **Stock Splits:** Adjustments to share count and dividend
        - **Corporate Actions:** M&A activity affects dividend payments
        
        **Settlement:**
        - Cash settlement on dividend payment dates
        - No physical delivery of shares
        - Mark-to-market between payments
        """)

if __name__ == "__main__":
    run()
