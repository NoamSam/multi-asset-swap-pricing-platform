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

def calculate_forward_fx_rate(spot_rate, eur_rate, usd_rate, time_to_maturity):
    """Calculate forward FX rate using interest rate parity"""
    # Forward = Spot × (1 + r_USD × T) / (1 + r_EUR × T)
    forward_rate = spot_rate * (1 + usd_rate * time_to_maturity) / (1 + eur_rate * time_to_maturity)
    return forward_rate

def calculate_fx_swap_cashflows(notional_eur, spot_rate, forward_rate, maturity_date, start_date):
    """Calculate FX Swap cash flows"""
    # Convert EUR notional to USD at spot rate
    notional_usd = notional_eur * spot_rate
    
    # Time to maturity in years
    time_to_maturity = (maturity_date - start_date).days / 365.0
    
    # Near leg (spot): Sell EUR, Buy USD
    near_leg = {
        'date': start_date,
        'leg_type': 'Near (Spot)',
        'eur_flow': -notional_eur,  # Sell EUR
        'usd_flow': notional_usd,   # Buy USD
        'fx_rate': spot_rate,
        'days_from_start': 0
    }
    
    # Far leg (forward): Buy EUR, Sell USD
    far_leg = {
        'date': maturity_date,
        'leg_type': 'Far (Forward)',
        'eur_flow': notional_eur,   # Buy EUR
        'usd_flow': -notional_eur * forward_rate,  # Sell USD at forward rate
        'fx_rate': forward_rate,
        'days_from_start': (maturity_date - start_date).days
    }
    
    return pd.DataFrame([near_leg, far_leg])

def calculate_fx_swap_pnl(spot_rate, forward_rate, current_spot, current_forward, notional_eur):
    """Calculate mark-to-market P&L of FX swap"""
    # Original swap: Sell EUR spot, Buy EUR forward
    original_usd_received = notional_eur * spot_rate
    original_usd_to_pay = notional_eur * forward_rate
    
    # Current market rates for unwinding
    current_usd_to_pay = notional_eur * current_spot  # Cost to buy EUR spot now
    current_usd_received = notional_eur * current_forward  # USD received from selling EUR forward
    
    # P&L components
    spot_pnl = original_usd_received - current_usd_to_pay
    forward_pnl = current_usd_received - original_usd_to_pay
    total_pnl = spot_pnl + forward_pnl
    
    return {
        'spot_pnl_usd': spot_pnl,
        'forward_pnl_usd': forward_pnl,
        'total_pnl_usd': total_pnl,
        'total_pnl_eur': total_pnl / current_spot
    }

def plot_fx_analysis(eur_df, usd_df, selected_date, spot_rate, forward_rate):
    """Plot FX and interest rate analysis"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # Filter data around selected date for charts
    start_plot = selected_date - timedelta(days=90)
    end_plot = selected_date + timedelta(days=30)
    
    # EUR vs USD interest rates
    if eur_df is not None and usd_df is not None:
        eur_filtered = eur_df[(eur_df['date'] >= start_plot) & (eur_df['date'] <= end_plot)]
        usd_filtered = usd_df[(usd_df['date'] >= start_plot) & (usd_df['date'] <= end_plot)]
        
        if not eur_filtered.empty:
            ax1.plot(eur_filtered['date'], eur_filtered['rate'], 
                    label='EUR (OIS)', color='blue', linewidth=2)
        if not usd_filtered.empty:
            ax1.plot(usd_filtered['date'], usd_filtered['rate'], 
                    label='USD (SOFR)', color='green', linewidth=2)
        
        ax1.axvline(x=selected_date, color='red', linestyle='--', alpha=0.7)
        ax1.set_title('Interest Rate Curves (EUR vs USD)')
        ax1.set_ylabel('Rate (%)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    
    # Interest rate differential - Start from actual data start date
    if eur_df is not None and usd_df is not None:
        # Use actual data start date instead of arbitrary 90 days
        eur_start = eur_df['date'].min()
        usd_start = usd_df['date'].min()
        actual_start = max(eur_start, usd_start)  # Start when both curves have data
        
        # End at selected date + 30 days for forward view
        actual_end = selected_date + timedelta(days=30)
        
        # Create date range from actual data start to end
        date_range = pd.date_range(start=actual_start, end=actual_end, freq='D')
        rate_diffs = []
        plot_dates = []
        
        for date in date_range:
            try:
                eur_rate = interpolate_rate(eur_df, date) * 100  # Convert to percentage
                usd_rate = interpolate_rate(usd_df, date) * 100  # Convert to percentage
                rate_diff = usd_rate - eur_rate
                rate_diffs.append(rate_diff)
                plot_dates.append(date)
            except:
                continue
        
        if rate_diffs and plot_dates:
            ax2.plot(plot_dates, rate_diffs, 
                    color='purple', linewidth=2, label='USD - EUR Rate Diff (%)')
            ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            ax2.axvline(x=selected_date, color='red', linestyle='--', alpha=0.7)
            ax2.set_title('Interest Rate Differential (USD - EUR)')
            ax2.set_ylabel('Rate Difference (%)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Add current differential as text
            current_diff = rate_diffs[-1] if rate_diffs else 0
            ax2.text(0.02, 0.98, f'Current: {current_diff:.2f}%', 
                    transform=ax2.transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"),
                    verticalalignment='top')
            
            # Add data range info
            ax2.text(0.02, 0.02, f'Data: {actual_start.strftime("%Y-%m-%d")} to {actual_end.strftime("%Y-%m-%d")}', 
                    transform=ax2.transAxes, fontsize=8, alpha=0.7,
                    verticalalignment='bottom')
        else:
            ax2.text(0.5, 0.5, 'Unable to calculate rate differential\n(Check curve data)', 
                    ha='center', va='center', transform=ax2.transAxes, 
                    fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    # FX rates comparison (theoretical)
    ax3.bar(['Spot Rate', 'Forward Rate (3M)'], [spot_rate, forward_rate], 
           color=['blue', 'orange'], alpha=0.7)
    ax3.set_title('EUR/USD Exchange Rates')
    ax3.set_ylabel('Exchange Rate')
    
    # Add value labels on bars
    for i, (label, value) in enumerate(zip(['Spot', 'Forward'], [spot_rate, forward_rate])):
        ax3.text(i, value + 0.001, f'{value:.4f}', ha='center', va='bottom')
    
    ax3.grid(True, alpha=0.3)
    
    # Forward premium/discount with pip explanation
    forward_points = (forward_rate - spot_rate) * 10000  # in pips
    premium_discount = "Premium" if forward_points > 0 else "Discount"
    
    ax4.bar(['Forward Points'], [forward_points], 
           color='green' if forward_points > 0 else 'red', alpha=0.7)
    ax4.set_title(f'Forward Points (3M EUR {premium_discount})')
    ax4.set_ylabel('Points (pips)')
    ax4.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax4.text(0, forward_points + (1 if forward_points > 0 else -1), 
             f'{forward_points:.1f} pips', ha='center', va='bottom' if forward_points > 0 else 'top')
    
    # Add pip explanation
    pip_explanation = f"1 pip = 0.0001 for EUR/USD\n{forward_points:.1f} pips = {forward_points*0.0001:.4f} rate difference"
    ax4.text(0.02, 0.98, pip_explanation, transform=ax4.transAxes, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8),
             verticalalignment='top', fontsize=9)
    
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_cashflow_analysis(cashflows_df, spot_rate, forward_rate):
    """Plot FX swap cash flow analysis"""
    if cashflows_df.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, 'No cash flow data available', 
                ha='center', va='center', transform=ax.transAxes, fontsize=16)
        return fig
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    
    # Cash flows by currency
    dates = cashflows_df['leg_type']
    eur_flows = cashflows_df['eur_flow']
    usd_flows = cashflows_df['usd_flow']
    
    x_pos = np.arange(len(dates))
    width = 0.35
    
    bars1 = ax1.bar(x_pos - width/2, eur_flows, width, label='EUR Flows', color='blue', alpha=0.7)
    bars2 = ax1.bar(x_pos + width/2, usd_flows, width, label='USD Flows', color='green', alpha=0.7)
    
    # Add value labels on bars
    for bar, value in zip(bars1, eur_flows):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + (0.01 * abs(height)),
                f'€{value:,.0f}', ha='center', va='bottom' if height > 0 else 'top')
    
    for bar, value in zip(bars2, usd_flows):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + (0.01 * abs(height)),
                f'${value:,.0f}', ha='center', va='bottom' if height > 0 else 'top')
    
    ax1.set_title('FX Swap Cash Flows')
    ax1.set_ylabel('Cash Flow Amount')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(dates)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    
    # Exchange rates
    rates = [spot_rate, forward_rate]
    rate_labels = ['Spot Rate', 'Forward Rate']
    
    bars = ax2.bar(rate_labels, rates, color=['blue', 'orange'], alpha=0.7)
    ax2.set_title('Exchange Rates Used')
    ax2.set_ylabel('EUR/USD Rate')
    
    # Add value labels
    for bar, value in zip(bars, rates):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{value:.4f}', ha='center', va='bottom')
    
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def run():
    st.header("FX Swap")
    
    # Load interest rate data for EUR and USD
    eur_df = load_curve_data("eur/ois_eur.csv")
    usd_df = load_curve_data("usd/usd_sofr.csv")  # Use actual USD SOFR data
    
    # Swap direction toggle - placed at header level
    col_title, col_toggle = st.columns([3, 1]) 
    with col_title:
        pass  # Keep title space
    with col_toggle:
        swap_direction = st.toggle("Reverse Legs", value=False, help="Switch EUR/USD direction")
    
    # Update subtitle based on direction
    if swap_direction:
        st.subheader("USD/EUR Spot vs 3-Month Forward")
    else:
        st.subheader("EUR/USD Spot vs 3-Month Forward")

    # Sidebar parameters
    with st.sidebar:
        st.header("FX Swap Parameters")
        
        # Contract details
        notional_usd = st.number_input("Notional (USD)", value=1_000_000, step=100_000)

        # Rate input method
        rate_method = st.radio("Rate Method", ["Manual Fixed Rate", "Par Swap Rate (Zero NPV)"])
        
        # FX rates input - positioned after rate method
        if rate_method == "Manual Fixed Rate":
            spot_rate = st.number_input("Spot EUR/USD Rate", value=1.0850, step=0.0001, format="%.4f")
            forward_rate = st.number_input("Forward EUR/USD Rate", value=1.0900, step=0.0001, format="%.4f")
        else:
            # For par rate, show disabled fields (would need par calculation implementation)
            st.number_input("Spot EUR/USD Rate", value=1.0850, step=0.0001, format="%.4f", disabled=True,
                           help="Par FX rate calculation not yet implemented")
            st.number_input("Forward EUR/USD Rate", value=1.0900, step=0.0001, format="%.4f", disabled=True,
                           help="Par FX rate calculation not yet implemented")
            spot_rate = 1.0850
            forward_rate = 1.0900

        st.markdown("---")
        
        # Date selection
        st.subheader("Trade Date")
        if eur_df is not None:
            min_date = eur_df['date'].min().date()
            max_date = eur_df['date'].max().date()
            
            selected_date = st.date_input(
                "Select trade date",
                value=min_date + timedelta(days=30),
                min_value=min_date,
                max_value=max_date
            )
        else:
            selected_date = datetime.now().date()
        
        selected_datetime = pd.to_datetime(selected_date)
        
        # Add maturity frequency options for FX swaps
        st.subheader("Maturity Options")
        maturity_options = {
            "3 Months (Standard)": 90,
            "6 Months": 180,
            "1 Year": 365,
            "2 Years": 730,
            "Custom (Days)": 0
        }
        
        maturity_choice = st.selectbox("Select Maturity", list(maturity_options.keys()), index=0)
        
        if maturity_choice == "Custom (Days)":
            maturity_days = st.number_input("Custom Maturity (Days)", value=90, min_value=1, max_value=3650, step=1)
        else:
            maturity_days = maturity_options[maturity_choice]
        
        maturity_date = selected_datetime + timedelta(days=maturity_days)
        
        st.write(f"**Maturity Date:** {maturity_date.strftime('%Y-%m-%d')}")
        
        st.markdown("---")
        st.subheader("Market Data Status")
        if eur_df is not None:
            st.success(f"✅ EUR Rates (OIS): {len(eur_df)} points")
        else:
            st.error("❌ EUR rate data not available")
            
        if usd_df is not None:
            st.success(f"✅ USD Rates (SOFR): {len(usd_df)} points")
        else:
            st.warning("⚠️ USD rate data not available - using manual inputs")

    # Main content layout
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("FX Swap Analysis")
        
        if eur_df is not None:
            # Calculate current market rates
            current_eur_rate = interpolate_rate(eur_df, selected_datetime)
            
            # Use USD curve if available, otherwise add differential
            if usd_df is not None:
                current_usd_rate = interpolate_rate(usd_df, selected_datetime)
            else:
                current_usd_rate = current_eur_rate + 0.015  # Placeholder differential
            
            # Calculate FX swap details
            notional_eur = notional_usd / spot_rate
            forward_points = (forward_rate - spot_rate) * 10000
            
            # Create metrics
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric("Spot EUR/USD", f"{spot_rate:.4f}")
            with metric_col2:
                st.metric("Forward EUR/USD (3M)", f"{forward_rate:.4f}")
            with metric_col3:
                premium_discount = "Premium" if forward_points > 0 else "Discount"
                # Add pip explanation in the metric
                st.metric("Forward Points", f"{forward_points:+.1f} pips", 
                         f"{premium_discount} ({forward_points*0.0001:+.4f})")
            
            # Notional amounts
            st.subheader("Notional Amounts")
            notional_col1, notional_col2, notional_col3 = st.columns(3)
            with notional_col1:
                st.metric("EUR Notional", f"€{notional_eur:,.0f}")
            with notional_col2:
                st.metric("USD Equivalent (Spot)", f"${notional_usd:,.0f}")
            with notional_col3:
                usd_forward = notional_eur * forward_rate
                st.metric("USD at Forward", f"${usd_forward:,.0f}")
            
            # Calculate cash flows
            cashflows_df = calculate_fx_swap_cashflows(
                notional_eur, spot_rate, forward_rate, maturity_date, selected_datetime
            )
            
            # FX Swap transaction summary
            st.subheader("Transaction Summary")
            
            # Near leg (today)
            st.write("**Near Leg (Spot - Today):**")
            near_col1, near_col2 = st.columns(2)
            with near_col1:
                if swap_direction:
                    st.write(f"• Buy EUR {notional_eur:,.0f}")
                    st.write(f"• Sell USD {notional_usd:,.0f}")
                else:
                    st.write(f"• Sell EUR {notional_eur:,.0f}")
                    st.write(f"• Buy USD {notional_usd:,.0f}")
            with near_col2:
                st.write(f"• Rate: {spot_rate:.4f}")
                st.write(f"• Date: {selected_date}")
            
            # Far leg (maturity)
            st.write("**Far Leg (Forward - 3 Months):**")
            far_col1, far_col2 = st.columns(2)
            with far_col1:
                if swap_direction:
                    st.write(f"• Sell EUR {notional_eur:,.0f}")
                    st.write(f"• Buy USD {notional_eur * forward_rate:,.0f}")
                else:
                    st.write(f"• Buy EUR {notional_eur:,.0f}")
                    st.write(f"• Sell USD {notional_eur * forward_rate:,.0f}")
            with far_col2:
                st.write(f"• Rate: {forward_rate:.4f}")
                st.write(f"• Date: {maturity_date.strftime('%Y-%m-%d')}")
            
            # Interest rate analysis
            st.subheader("Interest Rate Environment")
            rate_col1, rate_col2, rate_col3 = st.columns(3)
            with rate_col1:
                st.metric("EUR Rate (OIS)", f"{current_eur_rate*100:.3f}%")
            with rate_col2:
                curve_source = "SOFR" if usd_df is not None else "Estimated"
                st.metric(f"USD Rate ({curve_source})", f"{current_usd_rate*100:.3f}%")
            with rate_col3:
                rate_differential = current_usd_rate - current_eur_rate
                st.metric("Rate Differential", f"{rate_differential*100:+.3f}%", "USD - EUR")
            
            # Economic interpretation with pip context
            st.subheader("Market Interpretation")
            pip_value = abs(forward_points) * 0.0001
            if forward_points > 0:
                st.info(f"🔺 **EUR Forward Premium**: EUR is trading at a {forward_points:.1f} pip premium forward (= {pip_value:.4f} rate premium), indicating USD interest rates ({current_usd_rate*100:.3f}%) are higher than EUR rates ({current_eur_rate*100:.3f}%), making it more expensive to buy EUR forward.")
            else:
                st.info(f"🔻 **EUR Forward Discount**: EUR is trading at a {abs(forward_points):.1f} pip discount forward (= {pip_value:.4f} rate discount), indicating EUR interest rates ({current_eur_rate*100:.3f}%) are higher than USD rates ({current_usd_rate*100:.3f}%), making it cheaper to buy EUR forward.")
            
            # Forward rate validation with pip context
            theoretical_forward = calculate_forward_fx_rate(spot_rate, current_eur_rate, current_usd_rate, 3/12)
            forward_diff = (forward_rate - theoretical_forward) * 10000
            
            if abs(forward_diff) > 1:  # More than 1 pip difference
                st.warning(f"⚠️ **Forward Rate Check**: Market forward ({forward_rate:.4f}) differs from theoretical rate ({theoretical_forward:.4f}) by {forward_diff:+.1f} pips (= {forward_diff*0.0001:+.4f}). This could indicate market inefficiency or additional risk premiums.")
            else:
                st.success(f"✅ **Forward Rate Check**: Market rate aligns with interest rate parity (diff: {forward_diff:+.1f} pips = {forward_diff*0.0001:+.6f})")
        
        else:
            st.error("Cannot perform FX swap analysis without EUR rate data")
    
    with col2:
        # Charts and analysis
        if eur_df is not None:
            # Use USD data if available, otherwise use EUR as placeholder
            display_usd_df = usd_df if usd_df is not None else eur_df
            
            # FX and rates analysis
            fig_fx = plot_fx_analysis(eur_df, display_usd_df, selected_datetime, spot_rate, forward_rate)
            st.pyplot(fig_fx)
            
            # Cash flow visualization
            if 'cashflows_df' in locals() and not cashflows_df.empty:
                fig_cashflows = plot_cashflow_analysis(cashflows_df, spot_rate, forward_rate)
                st.pyplot(fig_cashflows)
                
                # Cash flows table
                with st.expander("FX Swap Cash Flows"):
                    display_df = cashflows_df.copy()
                    display_df['date'] = display_df['date'].dt.strftime('%Y-%m-%d')
                    display_df['eur_flow'] = display_df['eur_flow'].apply(lambda x: f"€{x:,.0f}")
                    display_df['usd_flow'] = display_df['usd_flow'].apply(lambda x: f"${x:,.0f}")
                    display_df['fx_rate'] = display_df['fx_rate'].apply(lambda x: f"{x:.4f}")
                    
                    st.dataframe(display_df, use_container_width=True)
        else:
            st.info("Charts will appear when market data is available")
    
    # Information section
    with st.expander("About FX Swaps"):
        st.markdown("""
        ### FX Swap - EUR/USD Spot vs Forward
        
        An FX Swap involves two simultaneous transactions: a spot FX transaction and a reverse forward FX transaction.
        
        **Structure:**
        - **Near Leg (Spot):** Exchange currencies at current spot rate
        - **Far Leg (Forward):** Reverse exchange at predetermined forward rate
        - **Settlement:** Physical delivery of both currencies
        
        **Key Concepts:**
        
        **Interest Rate Parity:**
        - Forward Rate = Spot Rate × (1 + r_USD × T) / (1 + r_EUR × T)
        - Forward points reflect interest rate differentials
        - Higher yielding currency trades at forward discount
        
        **Curves Used:**
        - **EUR OIS:** Euro Overnight Index Swap rates (risk-free EUR rate)
        - **USD SOFR:** Secured Overnight Financing Rate (risk-free USD rate)
        - **Differential:** USD SOFR - EUR OIS determines forward points
        
        **Forward Points:**
        - Difference between forward and spot rates (in pips)
        - Premium: Forward > Spot (positive points)
        - Discount: Forward < Spot (negative points)
        - Determined by interest rate differentials
        
        **Market Applications:**
        
        **Hedging:**
        - Lock in future FX rate for known cash flows
        - Eliminate FX risk on foreign investments
        - Match assets and liabilities in different currencies
        
        **Funding:**
        - Access foreign currency funding
        - Arbitrage interest rate differentials
        - Optimize funding costs across currencies
        
        **Speculation:**
        - Take views on forward points movement
        - Profit from interest rate differential changes
        - Currency carry trade strategies
        
        **Risk Factors:**
        - **FX Risk:** Exposure to spot rate movements
        - **Interest Rate Risk:** Changes in rate differentials
        - **Credit Risk:** Counterparty default risk
        - **Settlement Risk:** Delivery vs payment timing
        - **Rollover Risk:** Need to renew expiring swaps
        
        **Pricing Factors:**
        - Current spot FX rate
        - Interest rates in both currencies (OIS EUR vs SOFR USD)
        - Time to maturity
        - Market liquidity and credit spreads
        
        **Settlement:**
        - T+2 for spot leg (standard FX settlement)
        - Custom date for forward leg (typically 1 week to 1 year)
        - Full principal exchange in both currencies
        """)
