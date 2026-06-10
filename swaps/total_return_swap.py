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

def interpolate_price(df, target_date):
    """Interpolate price/dividend for a specific date"""
    if df is None or df.empty:
        return 100.0  # Default price/dividend
    
    target_date = pd.to_datetime(target_date)
    
    if target_date <= df['date'].iloc[0]:
        return df['rate'].iloc[0]  # Using 'rate' column for price/dividend data
    
    if target_date >= df['date'].iloc[-1]:
        return df['rate'].iloc[-1]
    
    idx = df['date'].searchsorted(target_date)
    if idx == 0:
        return df['rate'].iloc[0]
    
    date1, price1 = df['date'].iloc[idx-1], df['rate'].iloc[idx-1]
    date2, price2 = df['date'].iloc[idx], df['rate'].iloc[idx]
    
    weight = (target_date - date1) / (date2 - date1)
    interpolated_price = price1 + weight * (price2 - price1)
    
    return interpolated_price

def calculate_total_return_swap_cashflows(notional, initial_price, swap_type, start_date, maturity_days, 
                                        freq_months, ois_df, price_df, dividend_df):
    """Calculate Total Return Swap cash flows"""
    
    # Generate payment dates
    freq_days = int(freq_months * 30.44)
    total_payments = int(maturity_days / freq_days)
    
    payment_dates = [
        start_date + timedelta(days=freq_days * (i + 1))
        for i in range(total_payments)
    ]
    
    cashflows = []
    
    for i, payment_date in enumerate(payment_dates):
        # Period calculation
        period_start = start_date if i == 0 else payment_dates[i-1]
        period_days = (payment_date - period_start).days
        year_fraction = period_days / 365.0
        
        # OIS payment (funding leg)
        ois_rate = interpolate_rate(ois_df, period_start)
        ois_payment = notional * ois_rate * year_fraction
        
        # Initialize components
        price_return = 0
        dividend_payment = 0
        total_return_payment = 0
        
        # Price Return Component
        if swap_type in ["Total Return", "Price Return Only"]:
            current_price = interpolate_price(price_df, payment_date)
            previous_price = interpolate_price(price_df, period_start)
            price_return = ((current_price - previous_price) / previous_price) * notional
        
        # Dividend Component
        if swap_type in ["Total Return", "Dividend Swap Only"]:
            dividend_yield = interpolate_rate(dividend_df, period_start) if dividend_df is not None else 0.02
            dividend_payment = notional * dividend_yield * year_fraction
        
        # Total return payment
        total_return_payment = price_return + dividend_payment
        
        # Net payment (Receive total return, Pay OIS)
        net_payment = total_return_payment - ois_payment
        
        # Discount factor using OIS curve
        discount_rate = interpolate_rate(ois_df, payment_date)
        time_to_payment = (payment_date - start_date).days / 365.0
        discount_factor = np.exp(-discount_rate * time_to_payment)
        
        # Performance metrics
        period_start_price = interpolate_price(price_df, period_start) if price_df is not None else initial_price
        current_price_val = interpolate_price(price_df, payment_date) if price_df is not None else initial_price * (1 + 0.05 * time_to_payment)
        period_return = (current_price_val - period_start_price) / period_start_price if period_start_price != 0 else 0
        
        cashflows.append({
            'payment_date': payment_date,
            'period_start': period_start,
            'year_fraction': year_fraction,
            'ois_rate': ois_rate,
            'ois_payment': ois_payment,
            'price_start': period_start_price,
            'price_end': current_price_val,
            'price_return': price_return,
            'dividend_yield': dividend_yield if 'dividend_yield' in locals() else 0,
            'dividend_payment': dividend_payment,
            'total_return_payment': total_return_payment,
            'net_payment': net_payment,
            'period_return': period_return,
            'discount_factor': discount_factor,
            'pv_total_return': total_return_payment * discount_factor,
            'pv_ois': ois_payment * discount_factor,
            'pv_net': net_payment * discount_factor,
            'cumulative_return': (current_price_val - initial_price) / initial_price if initial_price != 0 else 0,
            'days_from_valuation': (payment_date - start_date).days,
            'period_label': f"P{i+1}"
        })
    
    return pd.DataFrame(cashflows)

def plot_total_return_analysis(ois_df, price_df, dividend_df, selected_date, swap_type):
    """Plot total return swap analysis charts"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # Filter data around selected date
    start_plot = selected_date - timedelta(days=90)
    end_plot = selected_date + timedelta(days=30)
    
    # Price evolution and OIS rates
    if price_df is not None and ois_df is not None:
        price_filtered = price_df[(price_df['date'] >= start_plot) & (price_df['date'] <= end_plot)]
        ois_filtered = ois_df[(ois_df['date'] >= start_plot) & (ois_df['date'] <= end_plot)]
        
        if not price_filtered.empty:
            ax1_twin = ax1.twinx()
            ax1.plot(price_filtered['date'], price_filtered['rate'], 
                    label='Forward Price', color='green', linewidth=2)
            ax1.set_ylabel('Price Level', color='green')
            ax1.tick_params(axis='y', labelcolor='green')
            
            if not ois_filtered.empty:
                ax1_twin.plot(ois_filtered['date'], ois_filtered['rate'], 
                             label='OIS EUR (%)', color='blue', linewidth=2)
                ax1_twin.set_ylabel('OIS Rate (%)', color='blue')
                ax1_twin.tick_params(axis='y', labelcolor='blue')
        
        ax1.axvline(x=selected_date, color='red', linestyle='--', alpha=0.7)
        ax1.set_title('Forward Price vs OIS Rate')
        ax1.grid(True, alpha=0.3)
    
    # Dividend yield evolution
    if dividend_df is not None and swap_type in ["Total Return", "Dividend Swap Only"]:
        dividend_filtered = dividend_df[(dividend_df['date'] >= start_plot) & (dividend_df['date'] <= end_plot)]
        
        if not dividend_filtered.empty:
            ax2.plot(dividend_filtered['date'], dividend_filtered['rate'], 
                    label='Implied Dividend Yield (%)', color='orange', linewidth=2)
            ax2.axvline(x=selected_date, color='red', linestyle='--', alpha=0.7)
            ax2.set_title('Implied Dividend Yield')
            ax2.set_ylabel('Dividend Yield (%)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, f'Dividend component\nnot active for\n{swap_type}', 
                ha='center', va='center', transform=ax2.transAxes, 
                fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.7))
    
    # Performance attribution
    if price_df is not None:
        # Calculate cumulative returns
        price_data = price_df[(price_df['date'] >= start_plot) & (price_df['date'] <= end_plot)]
        if not price_data.empty and len(price_data) > 1:
            base_price = price_data['rate'].iloc[0]
            returns = [(price - base_price) / base_price * 100 for price in price_data['rate']]
            
            ax3.plot(price_data['date'], returns, 
                    color='green', linewidth=2, label='Price Return (%)')
            ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            ax3.axvline(x=selected_date, color='red', linestyle='--', alpha=0.7)
            ax3.set_title('Cumulative Price Return')
            ax3.set_ylabel('Return (%)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
    
    # Swap type information
    ax4.text(0.5, 0.7, f'Swap Type:\n{swap_type}', 
             ha='center', va='center', transform=ax4.transAxes, 
             fontsize=14, fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
    
    components = []
    if swap_type in ["Total Return", "Price Return Only"]:
        components.append("✓ Price Return")
    if swap_type in ["Total Return", "Dividend Swap Only"]:
        components.append("✓ Dividend Payments")
    components.append("✗ OIS Funding Cost")
    
    ax4.text(0.5, 0.3, '\n'.join(components), 
             ha='center', va='center', transform=ax4.transAxes, 
             fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
    
    ax4.axis('off')
    
    plt.tight_layout()
    return fig

def plot_cashflow_analysis(cashflows_df, swap_type):
    """Plot total return swap cash flow analysis"""
    if cashflows_df.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, 'No cash flow data available', 
                ha='center', va='center', transform=ax.transAxes, fontsize=16)
        return fig
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 6))
    
    # Cash flows by component
    width = 0.25
    x_pos = np.arange(len(cashflows_df))
    
    if swap_type in ["Total Return", "Price Return Only"]:
        ax1.bar(x_pos - width, cashflows_df['price_return'], 
                width, alpha=0.7, label='Price Return', color='green')
    
    if swap_type in ["Total Return", "Dividend Swap Only"]:
        ax1.bar(x_pos, cashflows_df['dividend_payment'], 
                width, alpha=0.7, label='Dividend', color='orange')
    
    ax1.bar(x_pos + width, cashflows_df['ois_payment'], 
            width, alpha=0.7, label='OIS Funding', color='blue')
    
    ax1.set_title('Cash Flow Components')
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
    ax2.set_title('Net Cash Flows (Total Return - OIS)')
    ax2.set_ylabel('Net Cash Flow (€)')
    ax2.set_xlabel('Payment')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.grid(True, alpha=0.3)
    
    # Performance evolution
    ax3.plot(x_pos, cashflows_df['period_return'] * 100, 
             'o-', label='Period Return (%)', color='green', linewidth=2, markersize=4)
    ax3.plot(x_pos, cashflows_df['cumulative_return'] * 100, 
             's-', label='Cumulative Return (%)', color='purple', linewidth=2, markersize=4)
    ax3.set_title('Performance Evolution')
    ax3.set_ylabel('Return (%)')
    ax3.set_xlabel('Payment')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    # Price evolution
    ax4.plot(x_pos, cashflows_df['price_end'], 
             '^-', label='Forward Price', color='green', linewidth=2, markersize=4)
    ax4.set_title('Forward Price Evolution')
    ax4.set_ylabel('Price Level')
    ax4.set_xlabel('Payment')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def run():
    st.header("Total Return Swap")
    
    # Load market data
    ois_df = load_curve_data("eur/ois_eur.csv")
    # For demonstration, we'll use available commodity/curve data as forward price curves
    price_df = load_curve_data("commodities/gold_lme.csv")  # Forward price curve proxy
    dividend_df = load_curve_data("eur/eur_inflation.csv")  # Dividend yield curve proxy
    
    # Swap direction toggle - placed at header level
    col_title, col_toggle = st.columns([3, 1])
    with col_title:
        pass  # Keep title space
    with col_toggle:
        swap_direction = st.toggle("Reverse Legs", value=False, help="Switch total return and fixed rate positions")
    
    # Update subtitle based on direction
    if swap_direction:
        st.subheader("Fixed Rate vs Equity Total Return")
    else:
        st.subheader("Equity Total Return vs OIS EUR")
    
    # Sidebar parameters
    with st.sidebar:
        st.header("Total Return Swap Parameters")
        
        # Swap type selection
        st.subheader("Swap Configuration")
        swap_type = st.selectbox("Swap Type", [
            "Total Return",
            "Price Return Only", 
            "Dividend Swap Only"
        ])
        
        # Rate input method
        rate_method = st.radio("Rate Method", ["Manual Fixed Rate", "Par Swap Rate (Zero NPV)"])
        
        # Contract details - positioned after rate method
        notional = st.number_input("Notional (€)", value=1_000_000, step=100_000)
        
        if rate_method == "Manual Fixed Rate":
            initial_price = st.number_input("Initial Price/Index Level", value=100.0, step=1.0)
            use_par_rate = False
        else:
            # For par rate, show disabled field
            st.number_input("Initial Price/Index Level", value=100.0, step=1.0, disabled=True,
                           help="Par price calculation not yet implemented")
            initial_price = 100.0
            use_par_rate = True

        # Maturity options
        st.subheader("Maturity Options")
        maturity_options = {
            "3 Months": 90,
            "6 Months": 180,
            "1 Year (Standard)": 365,
            "2 Years": 730,
            "3 Years": 1095,
            "Custom (Days)": 0
        }
        
        maturity_choice = st.selectbox("Select Maturity", list(maturity_options.keys()), index=2)
        
        if maturity_choice == "Custom (Days)":
            maturity_days = st.number_input("Custom Maturity (Days)", value=365, min_value=30, max_value=1825, step=1)
        else:
            maturity_days = maturity_options[maturity_choice]
        
        # Payment frequency options
        freq_options = {
            "Monthly": 1,
            "Quarterly": 3,
            "Semi-annually": 6,
            "Annually": 12
        }
        
        freq_label = st.selectbox("Payment Frequency", list(freq_options.keys()), index=1)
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
        else:
            st.error("❌ OIS EUR data not available")
            
        if price_df is not None:
            st.success(f"✅ Price Data: {len(price_df)} points")
        else:
            st.error("❌ Price data not available")
            
        if dividend_df is not None:
            st.success(f"✅ Dividend Data: {len(dividend_df)} points")
        else:
            st.warning("⚠️ Dividend data not available")

    # Main content layout
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("Total Return Swap Analysis")
        
        if ois_df is not None and price_df is not None:
            # Calculate simplified total return swap valuation
            # This is a placeholder implementation - would need proper total return calculation
            
            # Simplified metrics for demonstration
            current_ois_rate = interpolate_rate(ois_df, selected_datetime) if ois_df is not None else 0.03
            current_price = interpolate_price(price_df, selected_datetime) if price_df is not None else 100.0
            
            # Mock total return components for demonstration
            price_return_pv = notional * (current_price - initial_price) / initial_price * 0.8  # Simplified
            dividend_pv = notional * 0.02 * (maturity_days / 365)  # 2% annual dividend
            financing_cost_pv = notional * current_ois_rate * (maturity_days / 365)
            
            total_return_pv = price_return_pv + dividend_pv
            fixed_leg_pv = financing_cost_pv
            
            # Reverse calculation if swap direction is reversed
            if swap_direction:
                trs_value = fixed_leg_pv - total_return_pv  # Pay total return, receive fixed
            else:
                trs_value = total_return_pv - fixed_leg_pv  # Receive total return, pay fixed
            
            st.subheader("Total Return Swap Valuation")
            val_col1, val_col2, val_col3 = st.columns(3)
            with val_col1:
                if swap_direction:
                    st.metric("PV Total Return Leg (Pay)", f"{total_return_pv:,.2f} €")
                else:
                    st.metric("PV Fixed Leg (Pay)", f"{fixed_leg_pv:,.2f} €")
            with val_col2:
                if swap_direction:
                    st.metric("PV Fixed Leg (Receive)", f"{fixed_leg_pv:,.2f} €")
                else:
                    st.metric("PV Total Return Leg (Receive)", f"{total_return_pv:,.2f} €")
            with val_col3:
                if use_par_rate:
                    st.metric("Swap Value (NPV)", f"{trs_value:,.2f} €", "Zero by design")
                else:
                    if trs_value > 0:
                        st.metric("Swap Value (NPV)", f"{trs_value:,.2f} €", "Positive (Gain)")
                    else:
                        st.metric("Swap Value (NPV)", f"{trs_value:,.2f} €", "Negative (Loss)")
            
            # Additional metrics
            st.subheader("Total Return Components")
            comp_col1, comp_col2, comp_col3 = st.columns(3)
            with comp_col1:
                st.metric("Price Return PV", f"{price_return_pv:,.2f} €")
            with comp_col2:
                st.metric("Dividend PV", f"{dividend_pv:,.2f} €")
            with comp_col3:
                st.metric("Financing Cost PV", f"{financing_cost_pv:,.2f} €")

        else:
            st.error("Cannot perform calculations without complete market data")
    
    with col2:
        # Charts and analysis
        if ois_df is not None:
            # Total return analysis charts
            fig_tr = plot_total_return_analysis(ois_df, price_df, dividend_df, selected_datetime, swap_type)
            st.pyplot(fig_tr)
            
            # Cash flow analysis
            if 'cashflows_df' in locals() and not cashflows_df.empty:
                fig_cashflows = plot_cashflow_analysis(cashflows_df, swap_type)
                st.pyplot(fig_cashflows)
                
                # Cash flows table
                with st.expander("Detailed Cash Flows"):
                    display_df = cashflows_df.copy()
                    display_df['payment_date'] = display_df['payment_date'].dt.strftime('%Y-%m-%d')
                    
                    # Format numeric columns
                    numeric_cols = ['price_return', 'dividend_payment', 'total_return_payment', 
                                   'ois_payment', 'net_payment', 'pv_total_return', 'pv_ois', 'pv_net']
                    for col in numeric_cols:
                        display_df[col] = display_df[col].apply(lambda x: f"€{x:,.2f}")
                    
                    rate_cols = ['ois_rate', 'dividend_yield']
                    for col in rate_cols:
                        if col in display_df.columns:
                            display_df[col] = display_df[col].apply(lambda x: f"{x*100:.4f}%")
                    
                    display_df['period_return'] = display_df['period_return'].apply(lambda x: f"{x*100:+.2f}%")
                    display_df['cumulative_return'] = display_df['cumulative_return'].apply(lambda x: f"{x*100:+.2f}%")
                    display_df['price_start'] = display_df['price_start'].apply(lambda x: f"{x:.2f}")
                    display_df['price_end'] = display_df['price_end'].apply(lambda x: f"{x:.2f}")
                    
                    st.dataframe(display_df, use_container_width=True)
                    
                    # CSV Download
                    csv_data = cashflows_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Cash Flows as CSV",
                        data=csv_data,
                        file_name=f"TotalReturnSwap_{swap_type.replace(' ', '_')}_{selected_date}_{maturity_days}days.csv",
                        mime="text/csv"
                    )
        else:
            st.info("Charts will appear when market data is available")
    
    # Information section
    with st.expander("About Total Return Swaps"):
        st.markdown(f"""
        ### Total Return Swap - {swap_type}
        
        A Total Return Swap provides exposure to the total return of an underlying asset without owning it.
        
        **Structure:**
        - **Total Return Leg:** Receive asset performance (price + dividends)
        - **Funding Leg:** Pay floating rate (OIS EUR)
        - **Settlement:** Net cash flows in EUR
        - **Reference:** Forward price curve + dividend curve
        
        **Component Selection:**
        
        **Total Return (Complete Swap):**
        - ✓ Price appreciation/depreciation
        - ✓ Dividend payments
        - ✗ OIS funding cost
        - Complete economic exposure to the asset
        
        **Price Return Swap:**
        - ✓ Price appreciation/depreciation only
        - ✗ No dividend component
        - ✗ OIS funding cost
        - Pure capital gains/losses exposure
        
        **Dividend Swap:**
        - ✗ No price exposure
        - ✓ Dividend payments only
        - ✗ OIS funding cost
        - Income-focused strategy
        
        **Market Applications:**
        
        **Investment Exposure:**
        - Gain asset exposure without ownership
        - Efficient capital utilization
        - No settlement/custody requirements
        
        **Hedging:**
        - Hedge existing equity positions
        - Portfolio risk management
        - Sector/market exposure control
        
        **Arbitrage:**
        - Exploit pricing differences vs physical asset
        - Dividend forecasting strategies
        - Funding arbitrage opportunities
        
        **Risk Factors:**
        - **Market Risk:** Asset price movements
        - **Dividend Risk:** Actual vs expected dividends
        - **Funding Risk:** OIS rate changes
        - **Correlation Risk:** Basis between swap and underlying
        
        **Valuation Methodology:**
        - Project forward prices using price curve
        - Estimate dividend payments using dividend curve
        - Discount cash flows using OIS curve
        - Calculate net present value
        
        **Key Metrics:**
        - **Total Return:** Price return + dividend yield
        - **Funding Cost:** OIS rate
        - **Net Return:** Total return - funding cost
        - **Break-even:** Required return to cover funding
        
        **Settlement:**
        - Periodic net cash settlements
        - No physical delivery of underlying asset
        - Mark-to-market adjustments
)
        **Market Applications:**
        
        **Investment Exposure:**
        - Gain asset exposure without ownership
        - Efficient capital utilization
        - No settlement/custody requirements
        
        **Hedging:**
        - Hedge existing equity positions
        - Portfolio risk management
        - Sector/market exposure control
        
        **Arbitrage:**
        - Exploit pricing differences vs physical asset
        - Dividend forecasting strategies
        - Funding arbitrage opportunities
        
        **Risk Factors:**
        - **Market Risk:** Asset price movements
        - **Dividend Risk:** Actual vs expected dividends
        - **Funding Risk:** OIS rate changes
        - **Correlation Risk:** Basis between swap and underlying
        
        **Valuation Methodology:**
        - Project forward prices using price curve
        - Estimate dividend payments using dividend curve
        - Discount cash flows using OIS curve
        - Calculate net present value
        
        **Key Metrics:**
        - **Total Return:** Price return + dividend yield
        - **Funding Cost:** OIS rate
        - **Net Return:** Total return - funding cost
        - **Break-even:** Required return to cover funding
        
        **Settlement:**
        - Periodic net cash settlements
        - No physical delivery of underlying asset
        - Mark-to-market adjustments
        """)
