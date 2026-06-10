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

def calculate_cds_cashflows(notional, cds_spread, recovery_rate, start_date, maturity_days, freq_months, 
                           ois_df, default_prob_df):
    """Calculate CDS cash flows for premium and protection legs"""
    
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
        year_fraction = period_days / 360.0  # ACT/360 convention
        
        # Premium leg payment (CDS spread)
        premium_payment = notional * cds_spread * year_fraction
        
        # Default probability and survival probability
        time_to_payment = (payment_date - start_date).days / 365.0
        cumulative_default_prob = interpolate_rate(default_prob_df, payment_date)
        survival_probability = 1 - cumulative_default_prob
        
        # Previous period survival probability
        prev_time = (period_start - start_date).days / 365.0 if i > 0 else 0
        prev_survival_prob = 1 - interpolate_rate(default_prob_df, period_start) if i > 0 else 1.0
        
        # Period default probability
        period_default_prob = prev_survival_prob - survival_probability
        
        # Expected protection payment (in case of default)
        loss_given_default = notional * (1 - recovery_rate)
        expected_protection_payment = loss_given_default * period_default_prob
        
        # Discount factor using OIS curve
        ois_rate = interpolate_rate(ois_df, payment_date)
        discount_factor = np.exp(-ois_rate * time_to_payment)
        
        # Adjust premium payment for survival probability
        adjusted_premium_payment = premium_payment * survival_probability
        
        # Net payment (Receive premium, Pay protection)
        net_payment = adjusted_premium_payment - expected_protection_payment
        
        # Credit spread calculation
        hazard_rate = -np.log(survival_probability) / time_to_payment if time_to_payment > 0 and survival_probability > 0 else 0
        credit_spread = hazard_rate * (1 - recovery_rate) * 10000  # in bps
        
        cashflows.append({
            'payment_date': payment_date,
            'period_start': period_start,
            'year_fraction': year_fraction,
            'premium_payment': premium_payment,
            'adjusted_premium_payment': adjusted_premium_payment,
            'expected_protection_payment': expected_protection_payment,
            'net_payment': net_payment,
            'survival_probability': survival_probability,
            'cumulative_default_prob': cumulative_default_prob,
            'period_default_prob': period_default_prob,
            'hazard_rate': hazard_rate,
            'credit_spread_bps': credit_spread,
            'ois_rate': ois_rate,
            'discount_factor': discount_factor,
            'pv_premium': adjusted_premium_payment * discount_factor,
            'pv_protection': expected_protection_payment * discount_factor,
            'pv_net': net_payment * discount_factor,
            'recovery_rate': recovery_rate,
            'loss_given_default': loss_given_default,
            'days_from_valuation': (payment_date - start_date).days,
            'period_label': f"P{i+1}"
        })
    
    return pd.DataFrame(cashflows)

def plot_credit_analysis(ois_df, default_prob_df, selected_date, recovery_rate):
    """Plot CDS analysis charts"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # Filter data around selected date
    start_plot = selected_date - timedelta(days=90)
    end_plot = selected_date + timedelta(days=365)
    
    # OIS rates and default probabilities
    if ois_df is not None and default_prob_df is not None:
        ois_filtered = ois_df[(ois_df['date'] >= start_plot) & (ois_df['date'] <= end_plot)]
        default_filtered = default_prob_df[(default_prob_df['date'] >= start_plot) & (default_prob_df['date'] <= end_plot)]
        
        if not ois_filtered.empty:
            ax1.plot(ois_filtered['date'], ois_filtered['rate'], 
                    label='OIS EUR (%)', color='blue', linewidth=2)
        
        if not default_filtered.empty:
            ax1_twin = ax1.twinx()
            ax1_twin.plot(default_filtered['date'], default_filtered['rate'] * 100, 
                         label='Default Probability (%)', color='red', linewidth=2)
            ax1_twin.set_ylabel('Default Probability (%)', color='red')
            ax1_twin.tick_params(axis='y', labelcolor='red')
        
        ax1.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
        ax1.set_title('OIS EUR vs Default Probability')
        ax1.set_ylabel('OIS Rate (%)', color='blue')
        ax1.tick_params(axis='y', labelcolor='blue')
        ax1.grid(True, alpha=0.3)
    
    # Survival probability curve
    if default_prob_df is not None:
        default_data = default_prob_df[(default_prob_df['date'] >= start_plot) & (default_prob_df['date'] <= end_plot)]
        if not default_data.empty:
            survival_probs = (1 - default_data['rate']) * 100
            ax2.plot(default_data['date'], survival_probs, 
                    label='Survival Probability (%)', color='green', linewidth=2)
            ax2.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
            ax2.set_title('Survival Probability Curve')
            ax2.set_ylabel('Survival Probability (%)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
    
    # Hazard rate calculation
    if default_prob_df is not None:
        # Calculate hazard rates over time
        hazard_rates = []
        plot_dates = []
        
        for date in default_data['date']:
            try:
                time_from_start = (date - selected_date).days / 365.0
                if time_from_start > 0:
                    default_prob = interpolate_rate(default_prob_df, date)
                    survival_prob = 1 - default_prob
                    if survival_prob > 0:
                        hazard_rate = -np.log(survival_prob) / time_from_start
                        hazard_rates.append(hazard_rate * 10000)  # in bps
                        plot_dates.append(date)
            except:
                continue
        
        if hazard_rates and plot_dates:
            ax3.plot(plot_dates, hazard_rates, 
                    color='orange', linewidth=2, label='Hazard Rate (bps)')
            ax3.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
            ax3.set_title('Hazard Rate Evolution')
            ax3.set_ylabel('Hazard Rate (bps)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
    
    # Recovery rate impact
    recovery_scenarios = [0.0, 0.2, 0.4, 0.6, 0.8]
    current_default_prob = interpolate_rate(default_prob_df, selected_date) if default_prob_df is not None else 0.02
    loss_rates = [(1 - r) * current_default_prob * 100 for r in recovery_scenarios]
    
    bars = ax4.bar([f"{r*100:.0f}%" for r in recovery_scenarios], loss_rates, 
                   color='red', alpha=0.7)
    ax4.set_title('Expected Loss by Recovery Rate')
    ax4.set_ylabel('Expected Loss (%)')
    ax4.set_xlabel('Recovery Rate')
    
    # Highlight current recovery rate
    current_idx = min(range(len(recovery_scenarios)), key=lambda i: abs(recovery_scenarios[i] - recovery_rate))
    bars[current_idx].set_color('darkred')
    
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_cashflow_analysis(cashflows_df):
    """Plot CDS cash flow analysis"""
    if cashflows_df.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, 'No cash flow data available', 
                ha='center', va='center', transform=ax.transAxes, fontsize=16)
        return fig
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 6))
    
    # Cash flows by component
    width = 0.35
    x_pos = np.arange(len(cashflows_df))
    
    ax1.bar(x_pos - width/2, cashflows_df['adjusted_premium_payment'], 
            width, alpha=0.7, label='Premium Leg', color='green')
    ax1.bar(x_pos + width/2, cashflows_df['expected_protection_payment'], 
            width, alpha=0.7, label='Protection Leg', color='red')
    ax1.set_title('CDS Cash Flow Components')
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
    ax2.set_title('Net Cash Flows (Premium - Protection)')
    ax2.set_ylabel('Net Cash Flow (€)')
    ax2.set_xlabel('Payment')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.grid(True, alpha=0.3)
    
    # Probability evolution
    ax3.plot(x_pos, cashflows_df['survival_probability'] * 100, 
             'o-', label='Survival Probability (%)', color='green', linewidth=2, markersize=4)
    ax3.plot(x_pos, cashflows_df['cumulative_default_prob'] * 100, 
             's-', label='Cumulative Default Prob (%)', color='red', linewidth=2, markersize=4)
    ax3.set_title('Probability Evolution')
    ax3.set_ylabel('Probability (%)')
    ax3.set_xlabel('Payment')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Credit spread evolution
    ax4.plot(x_pos, cashflows_df['credit_spread_bps'], 
             '^-', label='Credit Spread (bps)', color='orange', linewidth=2, markersize=4)
    ax4.plot(x_pos, cashflows_df['hazard_rate'] * 10000, 
             'v-', label='Hazard Rate (bps)', color='purple', linewidth=2, markersize=4)
    ax4.set_title('Credit Risk Metrics')
    ax4.set_ylabel('Spread/Rate (bps)')
    ax4.set_xlabel('Payment')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def run():
    st.header("Credit Default Swap (CDS)")
    
    # Load market data
    ois_df = load_curve_data("eur/ois_eur.csv")
    default_prob_df = load_curve_data("credit/default_prob.csv")

    # Swap direction toggle - placed at header level
    col_title, col_toggle = st.columns([3, 1])
    with col_title:
        st.subheader("Default Probability Curve vs OIS EUR")
    with col_toggle:
        swap_direction = st.toggle("Reverse Legs", value=False, help="Switch premium and protection positions")

    # Sidebar parameters
    with st.sidebar:
        st.header("CDS Parameters")
        
        # Show current swap structure
        if swap_direction:
            st.info("**Current Structure:**\n• Receive: Premium Payments\n• Pay: Default Protection")
        else:
            st.info("**Current Structure:**\n• Pay: Premium Payments\n• Receive: Default Protection")
        
        # Contract details
        st.subheader("Contract Structure")
        notional = st.number_input("Notional (€)", value=1_000_000, step=100_000)
        
        # Rate input method
        rate_method = st.radio("Rate Method", ["Manual Fixed Rate", "Par Swap Rate (Zero NPV)"])
        
        # CDS spread input - positioned after rate method
        if rate_method == "Manual Fixed Rate":
            cds_spread = st.number_input("CDS Spread (bps)", value=150.0, step=5.0) / 10000
        else:
            # For par rate, show disabled field
            st.number_input("CDS Spread (bps)", value=150.0, step=5.0, disabled=True,
                           help="Par CDS spread calculation not yet implemented")
            cds_spread = 0.015
        
        recovery_rate = st.number_input("Recovery Rate (%)", value=40.0, step=1.0) / 100
        
        # Reference entity
        reference_entity = st.text_input("Reference Entity", value="CORPORATE BOND")
        credit_rating = st.selectbox("Credit Rating", [
            "AAA", "AA+", "AA", "AA-", "A+", "A", "A-", 
            "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-",
            "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C"
        ], index=8)  # Default to BBB
        
        # Maturity options
        st.subheader("Maturity Options")
        maturity_options = {
            "1 Year": 365,
            "2 Years": 730,
            "3 Years": 1095,
            "5 Years (Standard)": 1825,
            "7 Years": 2555,
            "10 Years": 3650,
            "Custom (Days)": 0
        }
        
        maturity_choice = st.selectbox("Select Maturity", list(maturity_options.keys()), index=3)
        
        if maturity_choice == "Custom (Days)":
            maturity_days = st.number_input("Custom Maturity (Days)", value=1825, min_value=90, max_value=7300, step=1)
        else:
            maturity_days = maturity_options[maturity_choice]
        
        # Payment frequency options
        freq_options = {
            "Quarterly (3M)": 3,
            "Semi-annually (6M)": 6,
            "Annually": 12
        }
        
        freq_label = st.selectbox("Payment Frequency", list(freq_options.keys()), index=0)  # Default to Quarterly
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
            
        if default_prob_df is not None:
            st.success(f"✅ Default Probability: {len(default_prob_df)} points")
        else:
            st.error("❌ Default probability curve not available")

    # Main content layout
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("CDS Analysis")
        
        if ois_df is not None and default_prob_df is not None:
            # Get current rates
            ois_rate = interpolate_rate(ois_df, selected_datetime)
            current_default_prob = interpolate_rate(default_prob_df, selected_datetime)
            survival_probability = 1 - current_default_prob
            
            # Create metrics
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric("OIS EUR Rate", f"{ois_rate*100:.3f}%")
            with metric_col2:
                st.metric("Default Probability", f"{current_default_prob*100:.3f}%")
            with metric_col3:
                st.metric("Survival Probability", f"{survival_probability*100:.3f}%")
            
            # Credit metrics
            st.subheader("Credit Risk Analysis")
            time_to_maturity = maturity_days / 365.0
            hazard_rate = -np.log(survival_probability) / time_to_maturity if survival_probability > 0 else 0
            credit_spread = hazard_rate * (1 - recovery_rate) * 10000
            
            credit_col1, credit_col2, credit_col3 = st.columns(3)
            with credit_col1:
                st.metric("CDS Spread", f"{cds_spread*10000:.1f} bps")
            with credit_col2:
                st.metric("Implied Credit Spread", f"{credit_spread:.1f} bps")
            with credit_col3:
                spread_diff = (cds_spread*10000) - credit_spread
                st.metric("Spread Difference", f"{spread_diff:+.1f} bps", "Market vs Implied")
            
            # Calculate cash flows
            cashflows_df = calculate_cds_cashflows(
                notional, cds_spread, recovery_rate, selected_datetime, maturity_days,
                freq_months, ois_df, default_prob_df
            )
            
            # CDS valuation
            if not cashflows_df.empty:
                total_pv_premium = cashflows_df['pv_premium'].sum()
                total_pv_protection = cashflows_df['pv_protection'].sum()
                
                # Reverse calculation if swap direction is reversed
                if swap_direction:
                    cds_value = total_pv_protection - total_pv_premium
                else:
                    cds_value = total_pv_premium - total_pv_protection
                
                st.subheader("CDS Valuation")
                val_col1, val_col2, val_col3 = st.columns(3)
                with val_col1:
                    st.metric("PV Premium Leg", f"{total_pv_premium:,.2f} €")
                with val_col2:
                    st.metric("PV Protection Leg", f"{total_pv_protection:,.2f} €")
                with val_col3:
                    if cds_value > 0:
                        st.metric("CDS Value", f"{cds_value:,.2f} €", "Positive (Gain)")
                    else:
                        st.metric("CDS Value", f"{cds_value:,.2f} €", "Negative (Loss)")
                
                # Transaction Summary
                st.subheader("Transaction Summary")
                summary_col1, summary_col2 = st.columns(2)
                with summary_col1:
                    st.write("**Premium Leg (Pay):**")
                    st.write(f"• Reference: {reference_entity}")
                    st.write(f"• Notional: €{notional:,}")
                    st.write(f"• CDS Spread: {cds_spread*10000:.1f} bps")
                    st.write(f"• Frequency: {freq_label}")
                with summary_col2:
                    st.write("**Protection Leg (Receive):**")
                    st.write(f"• Credit Rating: {credit_rating}")
                    st.write(f"• Recovery Rate: {recovery_rate*100:.1f}%")
                    st.write(f"• Loss Given Default: {(1-recovery_rate)*100:.1f}%")
                    st.write(f"• Protection until: {maturity_date.strftime('%Y-%m-%d')}")
                
                # Risk Analysis
                st.subheader("Risk Analysis")
                expected_loss = current_default_prob * (1 - recovery_rate) * notional
                risk_premium = (cds_spread*10000) - (ois_rate*10000)
                
                risk_col1, risk_col2, risk_col3 = st.columns(3)
                with risk_col1:
                    st.metric("Expected Loss", f"€{expected_loss:,.0f}")
                with risk_col2:
                    st.metric("Risk Premium", f"{risk_premium:.1f} bps")
                with risk_col3:
                    if spread_diff > 10:
                        st.success("✅ CDS appears cheap")
                    elif spread_diff < -10:
                        st.warning("⚠️ CDS appears expensive")
                    else:
                        st.info("📊 CDS fairly valued")
                
                # Credit event scenarios
                st.subheader("Credit Event Scenarios")
                scenario_col1, scenario_col2 = st.columns(2)
                with scenario_col1:
                    st.write("**No Default Scenario:**")
                    no_default_pnl = total_pv_premium
                    st.write(f"• Total premium paid: €{no_default_pnl:,.0f}")
                    st.write(f"• Protection received: €0")
                    st.write(f"• Net P&L: €{-no_default_pnl:,.0f}")
                
                with scenario_col2:
                    st.write("**Immediate Default Scenario:**")
                    immediate_protection = notional * (1 - recovery_rate)
                    immediate_pnl = immediate_protection - (cds_spread * notional * 0.25)  # Quarterly accrual
                    st.write(f"• Protection received: €{immediate_protection:,.0f}")
                    st.write(f"• Accrued premium: €{cds_spread * notional * 0.25:,.0f}")
                    st.write(f"• Net P&L: €{immediate_pnl:,.0f}")
                
            else:
                st.error("Cannot calculate cash flows")
        
        else:
            st.error("Cannot perform calculations without market data")
    
    with col2:
        # Charts and analysis
        if ois_df is not None and default_prob_df is not None:
            # Credit analysis charts
            fig_credit = plot_credit_analysis(ois_df, default_prob_df, selected_datetime, recovery_rate)
            st.pyplot(fig_credit)
            
            # Cash flow analysis
            if 'cashflows_df' in locals() and not cashflows_df.empty:
                fig_cashflows = plot_cashflow_analysis(cashflows_df)
                st.pyplot(fig_cashflows)
                
                # Cash flows table
                with st.expander("Detailed Cash Flows"):
                    display_df = cashflows_df.copy()
                    display_df['payment_date'] = display_df['payment_date'].dt.strftime('%Y-%m-%d')
                    
                    # Format numeric columns
                    numeric_cols = ['premium_payment', 'adjusted_premium_payment', 'expected_protection_payment', 
                                   'net_payment', 'pv_premium', 'pv_protection', 'pv_net']
                    for col in numeric_cols:
                        display_df[col] = display_df[col].apply(lambda x: f"€{x:,.2f}")
                    
                    display_df['survival_probability'] = display_df['survival_probability'].apply(lambda x: f"{x*100:.3f}%")
                    display_df['cumulative_default_prob'] = display_df['cumulative_default_prob'].apply(lambda x: f"{x*100:.3f}%")
                    display_df['period_default_prob'] = display_df['period_default_prob'].apply(lambda x: f"{x*100:.4f}%")
                    display_df['ois_rate'] = display_df['ois_rate'].apply(lambda x: f"{x*100:.4f}%")
                    display_df['credit_spread_bps'] = display_df['credit_spread_bps'].apply(lambda x: f"{x:.1f}")
                    display_df['hazard_rate'] = display_df['hazard_rate'].apply(lambda x: f"{x*10000:.1f} bps")
                    
                    st.dataframe(display_df, use_container_width=True)
                    
                    # CSV Download
                    csv_data = cashflows_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Cash Flows as CSV",
                        data=csv_data,
                        file_name=f"CDS_{reference_entity.replace(' ', '_')}_{selected_date}_{maturity_days}days.csv",
                        mime="text/csv"
                    )
        else:
            st.info("Charts will appear when market data is available")
    
    # Information section
    with st.expander("About Credit Default Swaps"):
        st.markdown("""
        ### Credit Default Swap (CDS)
        
        A Credit Default Swap provides protection against the default of a reference entity (bond, loan, or company).
        
        **Structure:**
        - **Premium Leg:** Pay periodic premiums (CDS spread)
        - **Protection Leg:** Receive protection payment if credit event occurs
        - **Settlement:** Physical or cash settlement upon default
        - **Reference:** Default probability curve of reference entity
        
        **Key Features:**
        
        **Credit Protection:**
        - Insurance against default risk
        - Transfer credit exposure without asset transfer
        - Standardized contract terms
        
        **Market Pricing:**
        - CDS spread reflects market view of default risk
        - Compared to bond spreads for arbitrage
        - Liquidity varies by reference entity
        
        **Credit Events:**
        - Bankruptcy/insolvency
        - Failure to pay
        - Restructuring (debt modification)
        - Obligation acceleration
        
        **Market Applications:**
        
        **Hedging:**
        - Protect bond/loan portfolios against default
        - Hedge single-name credit exposure
        - Portfolio credit risk management
        
        **Speculation:**
        - Express views on credit quality deterioration/improvement
        - Relative value between credits
        - Capital structure arbitrage
        
        **Arbitrage:**
        - Basis trading (CDS vs cash bonds)
        - Curve trading (different maturities)
        - Index vs single-name arbitrage
        
        **Risk Factors:**
        - **Credit Risk:** Default of reference entity
        - **Spread Risk:** Changes in CDS spread levels
        - **Recovery Risk:** Actual vs assumed recovery rates
        - **Counterparty Risk:** CDS counterparty default
        - **Basis Risk:** CDS vs bond spread differences
        
        **Valuation Methodology:**
        - Model default probability over time
        - Calculate expected protection payments
        - Discount cash flows using risk-free rate (OIS)
        - Adjust premium payments for survival probability
        
        **Key Metrics:**
        - **Hazard Rate:** Instantaneous default probability
        - **Survival Probability:** Probability of no default
        - **Credit Spread:** Risk premium over risk-free rate
        - **Duration:** Price sensitivity to spread changes
        
        **Settlement:**
        - **Physical:** Deliver defaulted bonds, receive par
        - **Cash:** Receive (Par - Recovery Rate) × Notional
        - **Auction:** Market-determined recovery rate
        """)
