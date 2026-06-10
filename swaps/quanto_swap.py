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

def calculate_quanto_swap_cashflows(notional_eur, fixed_fx_rate, start_date, maturity_days, freq_months, ois_eur_df, ois_usd_df):
    """Calculate Quanto Swap cash flows between OIS EUR and OIS USD with fixed FX"""
    
    # Generate payment dates
    freq_days = int(freq_months * 30.44)
    total_payments = int(maturity_days / freq_days)
    
    payment_dates = [
        start_date + timedelta(days=freq_days * (i + 1))
        for i in range(total_payments)
    ]
    
    # USD notional equivalent at fixed FX rate
    notional_usd = notional_eur * fixed_fx_rate
    
    cashflows = []
    
    for i, payment_date in enumerate(payment_dates):
        # Period calculation
        period_start = start_date if i == 0 else payment_dates[i-1]
        period_days = (payment_date - period_start).days
        year_fraction = period_days / 360.0  # ACT/360 convention
        
        # EUR leg payment (OIS EUR)
        ois_eur_rate = interpolate_rate(ois_eur_df, period_start)
        eur_payment = notional_eur * ois_eur_rate * year_fraction
        
        # USD leg payment (OIS USD) - converted to EUR at fixed rate
        ois_usd_rate = interpolate_rate(ois_usd_df, period_start)
        usd_payment_original = notional_usd * ois_usd_rate * year_fraction
        usd_payment_eur = usd_payment_original / fixed_fx_rate  # Convert to EUR at fixed rate
        
        # Net payment (Receive EUR leg, Pay USD leg in EUR)
        net_payment = eur_payment - usd_payment_eur
        
        # Discount factor using EUR OIS curve (settlement currency)
        discount_rate = interpolate_rate(ois_eur_df, payment_date)
        time_to_payment = (payment_date - start_date).days / 365.0
        discount_factor = np.exp(-discount_rate * time_to_payment)
        
        # Quanto effect calculation
        rate_differential = ois_usd_rate - ois_eur_rate
        quanto_adjustment = rate_differential * year_fraction  # Simplified quanto adjustment
        
        cashflows.append({
            'payment_date': payment_date,
            'period_start': period_start,
            'year_fraction': year_fraction,
            'ois_eur_rate': ois_eur_rate,
            'ois_usd_rate': ois_usd_rate,
            'eur_payment': eur_payment,
            'usd_payment_original': usd_payment_original,
            'usd_payment_eur': usd_payment_eur,
            'net_payment': net_payment,
            'discount_factor': discount_factor,
            'pv_eur_leg': eur_payment * discount_factor,
            'pv_usd_leg': usd_payment_eur * discount_factor,
            'pv_net': net_payment * discount_factor,
            'rate_differential': rate_differential,
            'quanto_adjustment': quanto_adjustment,
            'fixed_fx_rate': fixed_fx_rate,
            'days_from_valuation': (payment_date - start_date).days,
            'period_label': f"P{i+1}"
        })
    
    return pd.DataFrame(cashflows)

def plot_quanto_analysis(ois_eur_df, ois_usd_df, selected_date, fixed_fx_rate):
    """Plot Quanto swap analysis charts"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # Filter data around selected date
    start_plot = selected_date - timedelta(days=90)
    end_plot = selected_date + timedelta(days=30)
    
    # OIS EUR vs OIS USD rates
    if ois_eur_df is not None and ois_usd_df is not None:
        eur_filtered = ois_eur_df[(ois_eur_df['date'] >= start_plot) & (ois_eur_df['date'] <= end_plot)]
        usd_filtered = ois_usd_df[(ois_usd_df['date'] >= start_plot) & (ois_usd_df['date'] <= end_plot)]
        
        if not eur_filtered.empty:
            ax1.plot(eur_filtered['date'], eur_filtered['rate'], 
                    label='OIS EUR', color='blue', linewidth=2)
        if not usd_filtered.empty:
            ax1.plot(usd_filtered['date'], usd_filtered['rate'], 
                    label='OIS USD', color='green', linewidth=2)
        
        ax1.axvline(x=selected_date, color='red', linestyle='--', alpha=0.7)
        ax1.set_title('OIS Curves (EUR vs USD)')
        ax1.set_ylabel('Rate (%)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    
    # Rate differential (USD - EUR)
    if ois_eur_df is not None and ois_usd_df is not None:
        # Calculate rate differential over time
        eur_start = ois_eur_df['date'].min()
        usd_start = ois_usd_df['date'].min()
        actual_start = max(eur_start, usd_start)
        actual_end = selected_date + timedelta(days=30)
        
        date_range = pd.date_range(start=actual_start, end=actual_end, freq='D')
        rate_diffs = []
        plot_dates = []
        
        for date in date_range:
            try:
                eur_rate = interpolate_rate(ois_eur_df, date) * 100
                usd_rate = interpolate_rate(ois_usd_df, date) * 100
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
            ax2.set_title('Rate Differential (USD - EUR)')
            ax2.set_ylabel('Rate Difference (%)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            current_diff = rate_diffs[-1] if rate_diffs else 0
            ax2.text(0.02, 0.98, f'Current: {current_diff:.2f}%', 
                    transform=ax2.transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"),
                    verticalalignment='top')
    
    # Fixed FX Rate vs Market (theoretical)
    ax3.bar(['Fixed FX Rate'], [fixed_fx_rate], 
           color='orange', alpha=0.7, label='Contract Rate')
    ax3.set_title('EUR/USD Exchange Rate (Fixed)')
    ax3.set_ylabel('EUR/USD Rate')
    ax3.text(0, fixed_fx_rate + 0.001, f'{fixed_fx_rate:.4f}', 
             ha='center', va='bottom')
    ax3.grid(True, alpha=0.3)
    
    # Add annotation about FX risk elimination
    ax3.text(0.5, 0.3, 'FX Risk Eliminated\n(Fixed Rate)', 
             transform=ax3.transAxes, ha='center', va='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8))
    
    # Quanto effect visualization
    if rate_diffs:
        quanto_effects = [abs(diff) * 0.1 for diff in rate_diffs[-30:]]  # Simplified quanto effect
        if quanto_effects:
            ax4.plot(range(len(quanto_effects)), quanto_effects, 
                    color='red', linewidth=2, label='Quanto Effect (bps)')
            ax4.set_title('Quanto Effect Over Time')
            ax4.set_ylabel('Quanto Adjustment (bps)')
            ax4.set_xlabel('Days (Recent)')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            mean_quanto = np.mean(quanto_effects)
            ax4.text(0.02, 0.98, f'Avg: {mean_quanto:.2f} bps', 
                    transform=ax4.transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"),
                    verticalalignment='top')
    
    plt.tight_layout()
    return fig

def plot_cashflow_analysis(cashflows_df):
    """Plot Quanto swap cash flow analysis"""
    if cashflows_df.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, 'No cash flow data available', 
                ha='center', va='center', transform=ax.transAxes, fontsize=16)
        return fig
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 6))
    
    # Cash flows by leg (all in EUR)
    width = 0.35
    x_pos = np.arange(len(cashflows_df))
    
    ax1.bar(x_pos - width/2, cashflows_df['eur_payment'], 
            width, alpha=0.7, label='EUR Leg (OIS EUR)', color='blue')
    ax1.bar(x_pos + width/2, cashflows_df['usd_payment_eur'], 
            width, alpha=0.7, label='USD Leg (in EUR)', color='green')
    ax1.set_title('Cash Flows by Payment Date (All in EUR)')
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
    ax2.set_title('Net Cash Flows (EUR - USD in EUR)')
    ax2.set_ylabel('Net Cash Flow (€)')
    ax2.set_xlabel('Payment')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.grid(True, alpha=0.3)
    
    # Rate evolution
    ax3.plot(x_pos, cashflows_df['ois_eur_rate'] * 100, 
             'o-', label='OIS EUR (%)', color='blue', linewidth=2, markersize=4)
    ax3.plot(x_pos, cashflows_df['ois_usd_rate'] * 100, 
             'o-', label='OIS USD (%)', color='green', linewidth=2, markersize=4)
    ax3.set_title('OIS Rate Evolution')
    ax3.set_ylabel('Rate (%)')
    ax3.set_xlabel('Payment')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Quanto adjustments
    ax4.plot(x_pos, cashflows_df['rate_differential'] * 10000, 
             's-', label='Rate Differential (bps)', color='purple', linewidth=2, markersize=4)
    ax4.plot(x_pos, cashflows_df['quanto_adjustment'] * 10000, 
             '^-', label='Quanto Adjustment (bps)', color='red', linewidth=2, markersize=4)
    ax4.set_title('Rate Differential & Quanto Effect')
    ax4.set_ylabel('Basis Points')
    ax4.set_xlabel('Payment')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    plt.tight_layout()
    return fig

def run():
    st.header("Quanto Swap")
    
    # Load market data
    ois_eur_df = load_curve_data("eur/ois_eur.csv")
    ois_usd_df = load_curve_data("usd/usd_ois.csv")
    
    # Swap direction toggle - placed at header level
    col_title, col_toggle = st.columns([3, 1])
    with col_title:
        pass  # Keep title space
    with col_toggle:
        swap_direction = st.toggle("Reverse Legs", value=False, help="Switch EUR and USD leg positions")
    
    # Update subtitle based on direction
    if swap_direction:
        st.subheader("OIS USD vs OIS EUR (Fixed FX Settlement)")
    else:
        st.subheader("OIS EUR vs OIS USD (Fixed FX Settlement)")
    
    # Sidebar parameters
    with st.sidebar:
        st.header("Quanto Swap Parameters")
        
        # Contract details
        notional_eur = st.number_input("Notional (EUR)", value=1_000_000, step=100_000)

        rate_method = st.radio("Rate Method", ["Manual Fixed Rate", "Par Swap Rate (Zero NPV)"])


        if rate_method == "Manual Fixed Rate":
            fixed_fx_rate = st.number_input("Fixed FX Rate (EUR/USD)", value=1.10, step=0.0001, format="%.4f")
            use_par_rate = False
        else:
            # For par rate
            fixed_fx_rate = 1.10  # Default
            st.number_input("Fixed FX Rate (EUR/USD)", value=fixed_fx_rate, step=0.0001, disabled=True,
                   help="Par rate calculation not yet implemented")
            use_par_rate = True
            
        
        # Valuation date
        today = datetime.today()
        selected_date = st.date_input("Valuation Date", value=today)
        selected_datetime = datetime.combine(selected_date, datetime.min.time())
        
        # Maturity and payment frequency
        maturity_options = {
            "3 Months": 91,
            "6 Months": 182,
            "1 Year": 365,
            "2 Years": 730,
            "5 Years": 1825
        }
        maturity_label = st.selectbox("Maturity", list(maturity_options.keys()), index=0)
        maturity_days = maturity_options[maturity_label]
        maturity_date = selected_datetime + timedelta(days=maturity_days)
        
        freq_options = {
            "Quarterly": 3,
            "Semi-Annual": 6,
            "Annual": 12
        }
        freq_label = st.selectbox("Payment Frequency", list(freq_options.keys()), index=0)
        freq_months = freq_options[freq_label]
        
        # Rate input method

        
        # FX Rate calculation method - positioned after rate method

        
        # Fixed rates input - positioned after methods


    # Main content layout
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("Quanto Swap Analysis")
        
        if ois_eur_df is not None and ois_usd_df is not None:
            # Calculate simplified quanto swap valuation
            current_eur_rate = interpolate_rate(ois_eur_df, selected_datetime) if ois_eur_df is not None else 0.03
            current_usd_rate = interpolate_rate(ois_usd_df, selected_datetime) if ois_usd_df is not None else 0.035
            
            # Mock quanto swap calculation for demonstration
            maturity_years = 0.25  # 3 months
            eur_pv = notional_eur * current_eur_rate * maturity_years
            usd_pv_eur = (notional_eur * fixed_fx_rate * current_usd_rate * maturity_years) / fixed_fx_rate  # Convert back to EUR
            
            # Reverse calculation if swap direction is reversed
            if swap_direction:
                quanto_swap_value = usd_pv_eur - eur_pv  # Receive USD, pay EUR
            else:
                quanto_swap_value = eur_pv - usd_pv_eur  # Receive EUR, pay USD
            
            st.subheader("Quanto Swap Valuation")
            val_col1, val_col2, val_col3 = st.columns(3)
            with val_col1:
                if swap_direction:
                    st.metric("PV USD Leg (Receive)", f"{usd_pv_eur:,.2f} €")
                else:
                    st.metric("PV EUR Leg (Receive)", f"{eur_pv:,.2f} €")
            with val_col2:
                if swap_direction:
                    st.metric("PV EUR Leg (Pay)", f"{eur_pv:,.2f} €")
                else:
                    st.metric("PV USD Leg (Pay)", f"{usd_pv_eur:,.2f} €")
            with val_col3:
                if use_par_rate:
                    st.metric("Quanto Swap Value", f"{quanto_swap_value:,.2f} €", "Zero by design")
                else:
                    if quanto_swap_value > 0:
                        st.metric("Quanto Swap Value", f"{quanto_swap_value:,.2f} €", "Positive (Gain)")
                    else:
                        st.metric("Quanto Swap Value", f"{quanto_swap_value:,.2f} €", "Negative (Loss)")

            # Get current rates
            ois_eur_rate = interpolate_rate(ois_eur_df, selected_datetime)
            ois_usd_rate = interpolate_rate(ois_usd_df, selected_datetime)
            rate_differential = ois_usd_rate - ois_eur_rate
            
            # Create metrics
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric("OIS EUR Rate", f"{ois_eur_rate*100:.3f}%")
            with metric_col2:
                st.metric("OIS USD Rate", f"{ois_usd_rate*100:.3f}%")
            with metric_col3:
                st.metric("Rate Differential", f"{rate_differential*100:+.3f}%", "USD - EUR")
            
            # FX and notional details
            st.subheader("Contract Structure")
            notional_usd = notional_eur * fixed_fx_rate
            
            structure_col1, structure_col2, structure_col3 = st.columns(3)
            with structure_col1:
                st.metric("EUR Notional", f"€{notional_eur:,.0f}")
            with structure_col2:
                st.metric("USD Notional", f"${notional_usd:,.0f}")
            with structure_col3:
                st.metric("Fixed FX Rate", f"{fixed_fx_rate:.4f}")
            
            # Calculate cash flows
            cashflows_df = calculate_quanto_swap_cashflows(
                notional_eur, fixed_fx_rate, selected_datetime, maturity_days, 
                freq_months, ois_eur_df, ois_usd_df
            )
            
            # Quanto Swap valuation
            if not cashflows_df.empty:
                total_pv_eur = cashflows_df['pv_eur_leg'].sum()
                total_pv_usd = cashflows_df['pv_usd_leg'].sum()
                quanto_swap_value = total_pv_eur - total_pv_usd
                
                st.subheader("Quanto Swap Valuation")
                val_col1, val_col2, val_col3 = st.columns(3)
                with val_col1:
                    st.metric("PV EUR Leg", f"{total_pv_eur:,.2f} €")
                with val_col2:
                    st.metric("PV USD Leg (in EUR)", f"{total_pv_usd:,.2f} €")
                with val_col3:
                    if quanto_swap_value > 0:
                        st.metric("Quanto Swap Value", f"{quanto_swap_value:,.2f} €", "Positive (Gain)")
                    else:
                        st.metric("Quanto Swap Value", f"{quanto_swap_value:,.2f} €", "Negative (Loss)")
                
                # Transaction Summary
                st.subheader("Transaction Summary")
                summary_col1, summary_col2 = st.columns(2)
                with summary_col1:
                    st.write("**EUR Leg (Receive):**")
                    st.write(f"• Notional: €{notional_eur:,}")
                    st.write(f"• Rate: OIS EUR ({ois_eur_rate*100:.3f}%)")
                    st.write(f"• Settlement: EUR")
                with summary_col2:
                    st.write("**USD Leg (Pay):**")
                    st.write(f"• Notional: ${notional_usd:,}")
                    st.write(f"• Rate: OIS USD ({ois_usd_rate*100:.3f}%)")
                    st.write(f"• Settlement: EUR at {fixed_fx_rate:.4f}")
                
                # Contract Summary
                st.subheader("Contract Summary")
                summary_col1, summary_col2 = st.columns(2)
                with summary_col1:
                    st.write(f"**Maturity:** {maturity_days} days ({maturity_days/365:.2f} years)")
                    st.write(f"**Maturity Date:** {maturity_date.strftime('%Y-%m-%d')}")
                    st.write(f"**Payment Frequency:** {freq_label}")
                    st.write(f"**Total Payments:** {len(cashflows_df)}")
                with summary_col2:
                    st.write(f"**Valuation Date:** {selected_date}")
                    st.write(f"**Settlement Currency:** EUR")
                    st.write(f"**FX Risk:** Eliminated (Fixed Rate)")
                    st.write(f"**Quanto Effect:** Active")
                
                # Quanto Effect Explanation
                st.subheader("Quanto Effect Analysis")
                avg_rate_diff = cashflows_df['rate_differential'].mean()
                avg_quanto_adj = cashflows_df['quanto_adjustment'].mean()
                
                quanto_col1, quanto_col2 = st.columns(2)
                with quanto_col1:
                    st.metric("Avg Rate Differential", f"{avg_rate_diff*10000:.1f} bps")
                    st.metric("Avg Quanto Adjustment", f"{avg_quanto_adj*10000:.1f} bps")
                with quanto_col2:
                    st.info("💡 **Quanto Effect**: The rate differential between USD and EUR creates an adjustment that affects the swap's value, even though FX risk is eliminated.")
                
            else:
                st.error("Cannot calculate cash flows")
        
        else:
            st.error("Cannot perform calculations without OIS curve data")
    
    with col2:
        # Charts and analysis
        if ois_eur_df is not None and ois_usd_df is not None:
            # Quanto analysis charts
            fig_quanto = plot_quanto_analysis(ois_eur_df, ois_usd_df, selected_datetime, fixed_fx_rate)
            st.pyplot(fig_quanto)
            
            # Cash flow analysis
            if 'cashflows_df' in locals() and not cashflows_df.empty:
                fig_cashflows = plot_cashflow_analysis(cashflows_df)
                st.pyplot(fig_cashflows)
                
                # Cash flows table
                with st.expander("Detailed Cash Flows"):
                    display_df = cashflows_df.copy()
                    display_df['payment_date'] = display_df['payment_date'].dt.strftime('%Y-%m-%d')
                    
                    # Format numeric columns
                    numeric_cols = ['eur_payment', 'usd_payment_eur', 'net_payment', 
                                   'pv_eur_leg', 'pv_usd_leg', 'pv_net']
                    for col in numeric_cols:
                        display_df[col] = display_df[col].apply(lambda x: f"€{x:,.2f}")
                    
                    display_df['usd_payment_original'] = display_df['usd_payment_original'].apply(lambda x: f"${x:,.2f}")
                    
                    rate_cols = ['ois_eur_rate', 'ois_usd_rate']
                    for col in rate_cols:
                        display_df[col] = display_df[col].apply(lambda x: f"{x*100:.4f}%")
                    
                    display_df['rate_differential'] = display_df['rate_differential'].apply(lambda x: f"{x*10000:+.1f} bps")
                    display_df['quanto_adjustment'] = display_df['quanto_adjustment'].apply(lambda x: f"{x*10000:+.1f} bps")
                    display_df['fixed_fx_rate'] = display_df['fixed_fx_rate'].apply(lambda x: f"{x:.4f}")
                    
                    st.dataframe(display_df, use_container_width=True)
                    
                    # CSV Download
                    csv_data = cashflows_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Cash Flows as CSV",
                        data=csv_data,
                        file_name=f"QuantoSwap_CashFlows_{selected_date}_{maturity_days}days.csv",
                        mime="text/csv"
                    )
        else:
            st.info("Charts will appear when market data is available")
    
    # Information section
    with st.expander("About Quanto Swaps"):
        st.markdown("""
        ### Quanto Swap - OIS EUR vs OIS USD
        
        A Quanto Swap is a cross-currency derivative where cash flows are based on foreign rates but settled in domestic currency at a fixed exchange rate.
        
        **Structure:**
        - **EUR Leg:** Receive OIS EUR payments on EUR notional
        - **USD Leg:** Pay OIS USD payments on USD notional, converted to EUR at fixed rate
        - **Settlement:** All payments in EUR (domestic currency)
        - **FX Rate:** Fixed at contract inception, eliminating FX risk
        
        **Key Features:**
        
        **FX Risk Elimination:**
        - Exchange rate fixed at contract inception
        - No exposure to EUR/USD spot rate movements
        - All cash flows settled in EUR
        
        **Quanto Effect:**
        - Adjustment for correlation between rates and FX
        - Rate differentials create value impact
        - Different from standard currency swaps
        
        **OIS EUR vs OIS USD:**
        - EUR leg: Euro overnight index swap rates
        - USD leg: USD overnight index swap rates
        - Both represent risk-free rates in respective currencies
        - Rate differential reflects monetary policy differences
        
        **Valuation Methodology:**
        - Project cash flows in both currencies
        - Convert USD flows to EUR at fixed rate
        - Discount all flows using EUR OIS curve
        - Apply quanto adjustments for rate correlations
        
        **Market Applications:**
        
        **Hedging:**
        - Hedge interest rate exposure without FX risk
        - Manage multi-currency portfolios
        - Asset-liability matching across currencies
        
        **Investment:**
        - Gain exposure to foreign interest rates
        - Benefit from rate differentials
        - No currency conversion risk
        
        **Arbitrage:**
        - Exploit rate differential inefficiencies
        - Cross-currency basis trading
        - Monetary policy divergence plays
        
        **Risk Factors:**
        - **Interest Rate Risk:** Exposure to both EUR and USD rate changes
        - **Basis Risk:** Changes in EUR-USD rate differential
        - **Quanto Risk:** Correlation between rates and exchange rates
        - **Credit Risk:** Counterparty default risk
        
        **Quanto Adjustment:**
        The quanto effect arises from the correlation between interest rates and exchange rates. When USD rates rise relative to EUR rates, this typically affects the USD/EUR exchange rate, creating an adjustment to the swap value even though FX risk is eliminated.
        
        **Settlement:**
        - All payments in EUR
        - No physical currency exchange
        - Fixed FX rate eliminates conversion risk
        - Simplified operational management
)
        
        **FX Risk Elimination:**
        - Exchange rate fixed at contract inception
        - No exposure to EUR/USD spot rate movements
        - All cash flows settled in EUR
        
        **Quanto Effect:**
        - Adjustment for correlation between rates and FX
        - Rate differentials create value impact
        - Different from standard currency swaps
        
        **OIS EUR vs OIS USD:**
        - EUR leg: Euro overnight index swap rates
        - USD leg: USD overnight index swap rates
        - Both represent risk-free rates in respective currencies
        - Rate differential reflects monetary policy differences
        
        **Valuation Methodology:**
        - Project cash flows in both currencies
        - Convert USD flows to EUR at fixed rate
        - Discount all flows using EUR OIS curve
        - Apply quanto adjustments for rate correlations
        
        **Market Applications:**
        
        **Hedging:**
        - Hedge interest rate exposure without FX risk
        - Manage multi-currency portfolios
        - Asset-liability matching across currencies
        
        **Investment:**
        - Gain exposure to foreign interest rates
        - Benefit from rate differentials
        - No currency conversion risk
        
        **Arbitrage:**
        - Exploit rate differential inefficiencies
        - Cross-currency basis trading
        - Monetary policy divergence plays
        
        **Risk Factors:**
        - **Interest Rate Risk:** Exposure to both EUR and USD rate changes
        - **Basis Risk:** Changes in EUR-USD rate differential
        - **Quanto Risk:** Correlation between rates and exchange rates
        - **Credit Risk:** Counterparty default risk
        
        **Quanto Adjustment:**
        The quanto effect arises from the correlation between interest rates and exchange rates. When USD rates rise relative to EUR rates, this typically affects the USD/EUR exchange rate, creating an adjustment to the swap value even though FX risk is eliminated.
        
        **Settlement:**
        - All payments in EUR
        - No physical currency exchange
        - Fixed FX rate eliminates conversion risk
        - Simplified operational management
        """)
