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

def calculate_lcds_cashflows(notional, lcds_spread, recovery_rate, start_date, maturity_days, freq_months, 
                            ois_df, loan_default_prob_df, loan_margin):
    """Calculate LCDS cash flows for premium and protection legs"""
    
    # Generate payment dates - fix to ensure proper payment schedule
    freq_days = int(freq_months * 30.44)
    
    # Calculate how many complete periods fit within maturity
    total_payments = max(1, int(maturity_days / freq_days))
    
    # If maturity is less than one period, adjust to have at least one payment at maturity
    if maturity_days < freq_days:
        payment_dates = [start_date + timedelta(days=maturity_days)]
    else:
        payment_dates = []
        for i in range(total_payments):
            payment_date = start_date + timedelta(days=freq_days * (i + 1))
            # Ensure payment doesn't exceed maturity
            max_payment_date = start_date + timedelta(days=maturity_days)
            if payment_date <= max_payment_date:
                payment_dates.append(payment_date)
        
        # Add final payment at maturity if there's significant time remaining
        if payment_dates:
            last_payment = payment_dates[-1]
            maturity_date = start_date + timedelta(days=maturity_days)
            remaining_days = (maturity_date - last_payment).days
            
            # If there are more than 30 days remaining, add final payment
            if remaining_days > 30:
                payment_dates.append(maturity_date)
        else:
            # Fallback: at least one payment at maturity
            payment_dates = [start_date + timedelta(days=maturity_days)]

    cashflows = []
    
    for i, payment_date in enumerate(payment_dates):
        # Period calculation
        period_start = start_date if i == 0 else payment_dates[i-1]
        period_days = (payment_date - period_start).days
        year_fraction = period_days / 360.0  # ACT/360 convention
        
        # Premium leg payment (LCDS spread)
        premium_payment = notional * lcds_spread * year_fraction
        
        # Loan default probability and survival probability
        time_to_payment = (payment_date - start_date).days / 365.0
        cumulative_default_prob = interpolate_rate(loan_default_prob_df, payment_date)
        survival_probability = 1 - cumulative_default_prob
        
        # Previous period survival probability
        prev_time = (period_start - start_date).days / 365.0 if i > 0 else 0
        prev_survival_prob = 1 - interpolate_rate(loan_default_prob_df, period_start) if i > 0 else 1.0
        
        # Period default probability
        period_default_prob = max(0, prev_survival_prob - survival_probability)
        
        # Expected protection payment (loan-specific)
        loss_given_default = notional * (1 - recovery_rate)
        expected_protection_payment = loss_given_default * period_default_prob
        
        # Loan accrued interest in case of default (key LCDS feature)
        accrued_interest = notional * loan_margin * (year_fraction / 2)  # Half period accrual
        
        # Total protection payment includes accrued interest
        total_protection_payment = expected_protection_payment + (accrued_interest * period_default_prob)
        
        # Discount factor using OIS curve
        ois_rate = interpolate_rate(ois_df, payment_date)
        discount_factor = np.exp(-ois_rate * time_to_payment)
        
        # Adjust premium payment for survival probability
        adjusted_premium_payment = premium_payment * survival_probability
        
        # Net payment (Receive premium, Pay protection)
        net_payment = adjusted_premium_payment - total_protection_payment
        
        # Loan-specific metrics
        hazard_rate = -np.log(survival_probability) / time_to_payment if time_to_payment > 0 and survival_probability > 0 else 0
        loan_credit_spread = hazard_rate * (1 - recovery_rate) * 10000  # in bps
        
        # Loan vs bond spread differential
        bond_equivalent_spread = loan_credit_spread * 0.85  # Loans typically trade tighter than bonds
        
        cashflows.append({
            'payment_date': payment_date,
            'period_start': period_start,
            'year_fraction': year_fraction,
            'premium_payment': premium_payment,
            'adjusted_premium_payment': adjusted_premium_payment,
            'expected_protection_payment': expected_protection_payment,
            'accrued_interest': accrued_interest,
            'total_protection_payment': total_protection_payment,
            'net_payment': net_payment,
            'survival_probability': survival_probability,
            'cumulative_default_prob': cumulative_default_prob,
            'period_default_prob': period_default_prob,
            'hazard_rate': hazard_rate,
            'loan_credit_spread_bps': loan_credit_spread,
            'bond_equivalent_spread_bps': bond_equivalent_spread,
            'loan_margin': loan_margin,
            'ois_rate': ois_rate,
            'discount_factor': discount_factor,
            'pv_premium': adjusted_premium_payment * discount_factor,
            'pv_protection': total_protection_payment * discount_factor,
            'pv_net': net_payment * discount_factor,
            'recovery_rate': recovery_rate,
            'loss_given_default': loss_given_default,
            'days_from_valuation': (payment_date - start_date).days,
            'period_label': f"P{i+1}"
        })
    
    return pd.DataFrame(cashflows)

def calculate_par_lcds_spread(notional, recovery_rate, start_date, maturity_days, freq_months, 
                             ois_df, loan_default_prob_df, loan_margin):
    """Calculate the par LCDS spread that makes PV(Premium) = PV(Protection)"""
    
    # Generate payment dates - use same logic as main calculation
    freq_days = int(freq_months * 30.44)
    
    # Calculate how many complete periods fit within maturity
    total_payments = max(1, int(maturity_days / freq_days))
    
    # If maturity is less than one period, adjust to have at least one payment at maturity
    if maturity_days < freq_days:
        payment_dates = [start_date + timedelta(days=maturity_days)]
    else:
        payment_dates = []
        for i in range(total_payments):
            payment_date = start_date + timedelta(days=freq_days * (i + 1))
            # Ensure payment doesn't exceed maturity
            max_payment_date = start_date + timedelta(days=maturity_days)
            if payment_date <= max_payment_date:
                payment_dates.append(payment_date)
        
        # Add final payment at maturity if there's significant time remaining
        if payment_dates:
            last_payment = payment_dates[-1]
            maturity_date = start_date + timedelta(days=maturity_days)
            remaining_days = (maturity_date - last_payment).days
            
            # If there are more than 30 days remaining, add final payment
            if remaining_days > 30:
                payment_dates.append(maturity_date)
        else:
            # Fallback: at least one payment at maturity
            payment_dates = [start_date + timedelta(days=maturity_days)]
    
    pv_protection_total = 0
    pv_premium_factor = 0
    
    for i, payment_date in enumerate(payment_dates):
        # Period calculation
        period_start = start_date if i == 0 else payment_dates[i-1]
        period_days = (payment_date - period_start).days
        year_fraction = period_days / 360.0
        
        # Loan default probability and survival probability
        time_to_payment = (payment_date - start_date).days / 365.0
        cumulative_default_prob = interpolate_rate(loan_default_prob_df, payment_date)
        survival_probability = 1 - cumulative_default_prob
        
        # Previous period survival probability
        prev_time = (period_start - start_date).days / 365.0 if i > 0 else 0
        prev_survival_prob = 1 - interpolate_rate(loan_default_prob_df, period_start) if i > 0 else 1.0
        
        # Period default probability
        period_default_prob = max(0, prev_survival_prob - survival_probability)
        
        # Expected protection payment (loan-specific)
        loss_given_default = notional * (1 - recovery_rate)
        expected_protection_payment = loss_given_default * period_default_prob
        
        # Loan accrued interest in case of default
        accrued_interest = notional * loan_margin * (year_fraction / 2)
        total_protection_payment = expected_protection_payment + (accrued_interest * period_default_prob)
        
        # Discount factor using OIS curve
        ois_rate = interpolate_rate(ois_df, payment_date)
        discount_factor = np.exp(-ois_rate * time_to_payment)
        
        # Accumulate PV of protection payments
        pv_protection_total += total_protection_payment * discount_factor
        
        # Accumulate premium factor (for premium leg)
        pv_premium_factor += notional * year_fraction * survival_probability * discount_factor
    
    # Par LCDS spread calculation
    par_lcds_spread = pv_protection_total / pv_premium_factor if pv_premium_factor > 0 else 0
    
    return par_lcds_spread, pv_protection_total, pv_premium_factor

def plot_loan_credit_analysis(ois_df, loan_default_prob_df, selected_date, recovery_rate, loan_margin, maturity_date):
    """Plot LCDS analysis charts for the entire contract duration"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # Filter data for the entire contract duration
    start_plot = selected_date - timedelta(days=30)  # Small buffer before valuation
    end_plot = maturity_date + timedelta(days=30)    # Small buffer after maturity
    
    # OIS rates and loan default probabilities for contract duration
    if ois_df is not None and loan_default_prob_df is not None:
        ois_filtered = ois_df[(ois_df['date'] >= start_plot) & (ois_df['date'] <= end_plot)]
        loan_default_filtered = loan_default_prob_df[(loan_default_prob_df['date'] >= start_plot) & (loan_default_prob_df['date'] <= end_plot)]
        
        if not ois_filtered.empty:
            ax1.plot(ois_filtered['date'], ois_filtered['rate'], 
                    label='OIS EUR (%)', color='blue', linewidth=2)
        
        if not loan_default_filtered.empty:
            ax1_twin = ax1.twinx()
            ax1_twin.plot(loan_default_filtered['date'], loan_default_filtered['rate'] * 100, 
                         label='Loan Default Prob (%)', color='red', linewidth=2)
            ax1_twin.set_ylabel('Default Probability (%)', color='red')
            ax1_twin.tick_params(axis='y', labelcolor='red')
        
        # Mark contract dates
        ax1.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7,
                   label=f'Valuation: {selected_date.strftime("%Y-%m-%d")}')
        ax1.set_title('OIS EUR vs Loan Default Probability (Contract Duration)')
        ax1.set_ylabel('OIS Rate (%)', color='blue')
        ax1.tick_params(axis='y', labelcolor='blue')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    
    # Loan survival probability and loan margin for contract duration
    if loan_default_prob_df is not None:
        loan_data = loan_default_prob_df[(loan_default_prob_df['date'] >= start_plot) & (loan_default_prob_df['date'] <= end_plot)]
        if not loan_data.empty:
            survival_probs = (1 - loan_data['rate']) * 100
            ax2.plot(loan_data['date'], survival_probs, 
                    label='Loan Survival Prob (%)', color='green', linewidth=2)
            
            # Add loan margin as horizontal line
            ax2_twin = ax2.twinx()
            ax2_twin.axhline(y=loan_margin*10000, color='orange', linestyle=':', linewidth=2, 
                           label=f'Loan Margin: {loan_margin*10000:.0f} bps')
            ax2_twin.set_ylabel('Loan Margin (bps)', color='orange')
            
            # Mark contract dates
            ax2.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
            ax2.set_title('Loan Survival Probability & Margin (Contract Duration)')
            ax2.set_ylabel('Survival Probability (%)')
            ax2.legend(loc='upper left')
            ax2_twin.legend(loc='upper right')
            ax2.grid(True, alpha=0.3)

    # Loan vs Bond spread comparison
    if loan_default_prob_df is not None:
        # Calculate loan and bond equivalent spreads
        loan_spreads = []
        bond_spreads = []
        plot_dates = []
        
        for date in loan_data['date']:
            try:
                time_from_start = (date - selected_date).days / 365.0
                if time_from_start > 0:
                    default_prob = interpolate_rate(loan_default_prob_df, date)
                    survival_prob = 1 - default_prob
                    if survival_prob > 0:
                        hazard_rate = -np.log(survival_prob) / time_from_start
                        loan_spread = hazard_rate * (1 - recovery_rate) * 10000  # bps
                        bond_spread = loan_spread * 0.85  # Loans trade tighter
                        
                        loan_spreads.append(loan_spread)
                        bond_spreads.append(bond_spread)
                        plot_dates.append(date)
            except:
                continue
        
        if loan_spreads and bond_spreads:
            ax3.plot(plot_dates, loan_spreads, 
                    color='red', linewidth=2, label='Loan Credit Spread (bps)')
            ax3.plot(plot_dates, bond_spreads, 
                    color='blue', linewidth=2, label='Bond Equivalent Spread (bps)')
            ax3.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
            ax3.set_title('Loan vs Bond Credit Spreads')
            ax3.set_ylabel('Credit Spread (bps)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
    
    # Recovery rate impact on loan protection
    recovery_scenarios = [0.2, 0.4, 0.6, 0.8, 0.9]  # Higher for loans than bonds
    current_default_prob = interpolate_rate(loan_default_prob_df, selected_date) if loan_default_prob_df is not None else 0.02
    
    # For loans, include accrued interest in loss calculation
    principal_loss = [(1 - r) * current_default_prob * 100 for r in recovery_scenarios]
    accrued_loss = [loan_margin * 0.5 * current_default_prob * 100 for r in recovery_scenarios]  # Half period accrual
    total_loss = [p + a for p, a in zip(principal_loss, accrued_loss)]
    
    width = 0.35
    x_pos = np.arange(len(recovery_scenarios))
    
    ax4.bar(x_pos - width/2, principal_loss, width, label='Principal Loss', color='red', alpha=0.7)
    ax4.bar(x_pos + width/2, accrued_loss, width, label='Accrued Interest', color='orange', alpha=0.7)
    
    ax4.set_title('LCDS Protection: Loss Components by Recovery')
    ax4.set_ylabel('Expected Loss (%)')
    ax4.set_xlabel('Recovery Rate')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f"{r*100:.0f}%" for r in recovery_scenarios])
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Highlight current recovery rate
    current_idx = min(range(len(recovery_scenarios)), key=lambda i: abs(recovery_scenarios[i] - recovery_rate))
    ax4.patches[current_idx].set_facecolor('darkred')
    ax4.patches[current_idx + len(recovery_scenarios)].set_facecolor('darkorange')
    
    plt.tight_layout()
    return fig

def plot_cashflow_analysis(cashflows_df):
    """Plot LCDS cash flow analysis"""
    if cashflows_df.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, 'No cash flow data available', 
                ha='center', va='center', transform=ax.transAxes, fontsize=16)
        return fig
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 6))
    
    # Cash flows by component (including accrued interest)
    width = 0.25
    x_pos = np.arange(len(cashflows_df))
    
    ax1.bar(x_pos - width, cashflows_df['adjusted_premium_payment'], 
            width, alpha=0.7, label='Premium Leg', color='green')
    ax1.bar(x_pos, cashflows_df['expected_protection_payment'], 
            width, alpha=0.7, label='Principal Protection', color='red')
    ax1.bar(x_pos + width, cashflows_df['accrued_interest'] * cashflows_df['period_default_prob'], 
            width, alpha=0.7, label='Accrued Interest', color='orange')
    
    ax1.set_title('LCDS Cash Flow Components')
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
    ax2.set_title('Net Cash Flows (Premium - Total Protection)')
    ax2.set_ylabel('Net Cash Flow (€)')
    ax2.set_xlabel('Payment')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.grid(True, alpha=0.3)
    
    # Loan probability evolution
    ax3.plot(x_pos, cashflows_df['survival_probability'] * 100, 
             'o-', label='Loan Survival Prob (%)', color='green', linewidth=2, markersize=4)
    ax3.plot(x_pos, cashflows_df['cumulative_default_prob'] * 100, 
             's-', label='Cumulative Default Prob (%)', color='red', linewidth=2, markersize=4)
    ax3.set_title('Loan Default Probability Evolution')
    ax3.set_ylabel('Probability (%)')
    ax3.set_xlabel('Payment')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Loan vs bond spread comparison
    ax4.plot(x_pos, cashflows_df['loan_credit_spread_bps'], 
             '^-', label='Loan Credit Spread (bps)', color='red', linewidth=2, markersize=4)
    ax4.plot(x_pos, cashflows_df['bond_equivalent_spread_bps'], 
             'v-', label='Bond Equivalent (bps)', color='blue', linewidth=2, markersize=4)
    ax4.plot(x_pos, cashflows_df['loan_margin'] * 10000, 
             's-', label='Loan Margin (bps)', color='orange', linewidth=2, markersize=4)
    ax4.set_title('Loan Credit Metrics')
    ax4.set_ylabel('Spread/Margin (bps)')
    ax4.set_xlabel('Payment')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def run():
    st.header("Loan Credit Default Swap (LCDS)")
    
    # Load market data
    ois_df = load_curve_data("eur/ois_eur.csv")
    loan_default_prob_df = load_curve_data("credit/syndicated_default.csv")

    # Swap direction toggle - placed at header level
    col_title, col_toggle = st.columns([3, 1])
    with col_title:
        pass  # Keep title space
    with col_toggle:
        swap_direction = st.toggle("Reverse Legs", value=False, help="Switch premium and protection positions")
    
    # Update subtitle based on direction
    if swap_direction:
        st.subheader("Default Protection vs Premium Payments")
    else:
        st.subheader("Syndicated Loan Default Protection vs OIS EUR")

    # Sidebar parameters
    with st.sidebar:
        st.header("LCDS Parameters")
        
        # Contract details
        st.subheader("Contract Structure")
        notional = st.number_input("Notional (€)", value=10_000_000, step=1_000_000)

        # Rate input method
        rate_method = st.radio("Rate Method", ["Manual Fixed Rate", "Par Swap Rate (Zero NPV)"])
        
        # LCDS spread input - positioned after rate method
        if rate_method == "Manual Fixed Rate":
            lcds_spread = st.number_input("LCDS Spread (bps)", value=200.0, step=5.0) / 10000
            use_par_spread = False
        else:
            # For par spread, we'll show a placeholder that gets updated later
            lcds_spread_placeholder = st.empty()
            use_par_spread = True
            lcds_spread = 0.02  # Temporary value, will be updated
        
        recovery_rate = st.number_input("Recovery Rate (%)", value=70.0, step=1.0) / 100  # Higher for loans
        
        # Set default loan margin for calculations (not user-configurable)
        loan_margin = 0.025  # 250 bps default
        facility_type = "Term Loan"  # Default facility type
        loan_rating = "BBB"  # Default rating
        
        # Maturity options
        st.subheader("Maturity Options")
        maturity_options = {
            "1 Year": 365,
            "2 Years": 730,
            "3 Years": 1095,
            "5 Years (Standard)": 1825,
            "7 Years": 2555,
            "Custom (Days)": 0
        }
        
        maturity_choice = st.selectbox("Select Maturity", list(maturity_options.keys()), index=3)
        
        if maturity_choice == "Custom (Days)":
            maturity_days = st.number_input("Custom Maturity (Days)", value=1825, min_value=90, max_value=5475, step=1)
        else:
            maturity_days = maturity_options[maturity_choice]
        
        # Payment frequency options with warnings for short maturities
        freq_options = {
            "Quarterly (3M)": 3,
            "Semi-annually (6M)": 6,
            "Annually": 12
        }
        
        freq_label = st.selectbox("Payment Frequency", list(freq_options.keys()), index=0)
        freq_months = freq_options[freq_label]
        
        # Show warning if maturity is too short for selected frequency
        freq_days = int(freq_months * 30.44)
        if maturity_days < freq_days:
            st.warning(f"⚠️ Maturity ({maturity_days} days) is shorter than payment frequency ({freq_days} days). Only one payment at maturity will occur.")
        elif maturity_days < freq_days * 2:
            expected_payments = max(1, int(maturity_days / freq_days))
            st.info(f"📅 Short maturity: Expect {expected_payments} payment(s) with {freq_label} frequency.")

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
        
        # Update par spread display if Par Swap Rate is selected
        if rate_method == "Par Swap Rate (Zero NPV)" and ois_df is not None and loan_default_prob_df is not None:
            # Calculate par spread with current parameters
            calculated_par_spread, _, _ = calculate_par_lcds_spread(
                notional, recovery_rate, selected_datetime, maturity_days, freq_months, 
                ois_df, loan_default_prob_df, loan_margin
            )
            
            # Update the placeholder with the calculated par spread
            with lcds_spread_placeholder.container():
                st.number_input("LCDS Spread (bps)", 
                               value=calculated_par_spread*10000, 
                               step=5.0, 
                               disabled=True, 
                               key="par_spread_display",
                               help="Automatically calculated par spread for zero NPV")
            lcds_spread = calculated_par_spread

        # Check for extrapolation needs
        if ois_df is not None and loan_default_prob_df is not None:
            ois_max_date = ois_df['date'].max()
            loan_max_date = loan_default_prob_df['date'].max()
            curve_max_date = min(ois_max_date, loan_max_date)
            
            if maturity_date > curve_max_date:
                days_beyond = (maturity_date - curve_max_date).days
                extrapolated_ois_rate = ois_df['rate'].iloc[-1]
                extrapolated_default_prob = loan_default_prob_df['rate'].iloc[-1]
                
                st.warning(f"⚠️ **Extrapolation Required**: Contract extends {days_beyond} days beyond available data ({curve_max_date.strftime('%Y-%m-%d')})")
                st.info(f"📊 **Extrapolated Values**: OIS EUR = {extrapolated_ois_rate:.3f}%, Loan Default Prob = {extrapolated_default_prob*100:.3f}% (constant from last available data)")
                
                coverage_pct = ((maturity_days - days_beyond) / maturity_days) * 100
                st.info(f"📈 **Data Coverage**: {coverage_pct:.1f}% of contract duration has actual market data")

        st.markdown("---")
        st.subheader("Market Data Status")
        if ois_df is not None:
            st.success(f"✅ OIS EUR: {len(ois_df)} points")
        else:
            st.error("❌ OIS EUR data not available")
            
        if loan_default_prob_df is not None:
            st.success(f"✅ Loan Default Probability: {len(loan_default_prob_df)} points")
        else:
            st.error("❌ Loan default probability curve not available")

    # Main content layout
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("LCDS Analysis")
        
        if ois_df is not None and loan_default_prob_df is not None:
            # Get current rates
            ois_rate = interpolate_rate(ois_df, selected_datetime)
            current_loan_default_prob = interpolate_rate(loan_default_prob_df, selected_datetime)
            loan_survival_probability = 1 - current_loan_default_prob
            
            # Create metrics
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric("OIS EUR Rate", f"{ois_rate*100:.3f}%")
            with metric_col2:
                st.metric("Loan Default Prob", f"{current_loan_default_prob*100:.3f}%")
            with metric_col3:
                st.metric("Loan Survival Prob", f"{loan_survival_probability*100:.3f}%")
            
            # Loan-specific metrics
            st.subheader("Loan Credit Risk Analysis")
            time_to_maturity = maturity_days / 365.0
            hazard_rate = -np.log(loan_survival_probability) / time_to_maturity if loan_survival_probability > 0 else 0
            loan_credit_spread = hazard_rate * (1 - recovery_rate) * 10000
            all_in_spread = loan_margin * 10000 + loan_credit_spread
            
            loan_col1, loan_col2, loan_col3 = st.columns(3)
            with loan_col1:
                st.metric("LCDS Spread", f"{lcds_spread*10000:.1f} bps")
            with loan_col2:
                st.metric("Implied Loan Spread", f"{loan_credit_spread:.1f} bps")
            with loan_col3:
                st.metric("All-in Spread", f"{all_in_spread:.1f} bps", "Margin + Credit")
            
            # Calculate cash flows
            cashflows_df = calculate_lcds_cashflows(
                notional, lcds_spread, recovery_rate, selected_datetime, maturity_days,
                freq_months, ois_df, loan_default_prob_df, loan_margin
            )
            
            # LCDS valuation
            if not cashflows_df.empty:
                total_pv_premium = cashflows_df['pv_premium'].sum()
                total_pv_protection = cashflows_df['pv_protection'].sum()
                
                # Reverse calculation if swap direction is reversed
                if swap_direction:
                    lcds_value = total_pv_protection - total_pv_premium
                else:
                    lcds_value = total_pv_premium - total_pv_protection
                
                st.subheader("LCDS Valuation")
                val_col1, val_col2, val_col3 = st.columns(3)
                with val_col1:
                    if swap_direction:
                        st.metric("PV Protection Leg (Receive)", f"{total_pv_protection:,.2f} €")
                    else:
                        st.metric("PV Premium Leg (Pay)", f"{total_pv_premium:,.2f} €")
                with val_col2:
                    if swap_direction:
                        st.metric("PV Premium Leg (Pay)", f"{total_pv_premium:,.2f} €")
                    else:
                        st.metric("PV Protection Leg (Receive)", f"{total_pv_protection:,.2f} €")
                with val_col3:
                    if lcds_value > 0:
                        st.metric("LCDS Value", f"{lcds_value:,.2f} €", "Positive (Gain)")
                    else:
                        st.metric("LCDS Value", f"{lcds_value:,.2f} €", "Negative (Loss)")
                
                # Transaction Summary
                st.subheader("Transaction Summary")
                summary_col1, summary_col2 = st.columns(2)
                with summary_col1:
                    st.write("**Premium Leg (Pay):**")
                    st.write(f"• Notional: €{notional:,}")
                    st.write(f"• LCDS Spread: {lcds_spread*10000:.1f} bps")
                with summary_col2:
                    st.write("**Protection Leg (Receive):**")
                    st.write(f"• Recovery Rate: {recovery_rate*100:.1f}%")
                    st.write(f"• Includes accrued interest protection")
                
                # Loan vs Bond comparison
                st.subheader("Loan vs Bond Analysis")
                bond_recovery = 0.40  # Typical bond recovery
                bond_equivalent_loss = (1 - bond_recovery) * current_loan_default_prob * notional
                loan_total_loss = (1 - recovery_rate) * current_loan_default_prob * notional
                accrued_exposure = loan_margin * notional * 0.25  # Quarter accrual
                
                comparison_col1, comparison_col2, comparison_col3 = st.columns(3)
                with comparison_col1:
                    st.metric("Bond Recovery Rate", f"{bond_recovery*100:.0f}%")
                    st.metric("Loan Recovery Rate", f"{recovery_rate*100:.0f}%")
                with comparison_col2:
                    st.metric("Bond Expected Loss", f"€{bond_equivalent_loss:,.0f}")
                    st.metric("Loan Expected Loss", f"€{loan_total_loss:,.0f}")
                with comparison_col3:
                    recovery_advantage = (bond_equivalent_loss - loan_total_loss) / notional * 10000
                    st.metric("Recovery Advantage", f"{recovery_advantage:+.1f} bps")
                    st.metric("Default Loan Margin", f"{loan_margin*10000:.0f} bps")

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
                    immediate_principal_protection = notional * (1 - recovery_rate)
                    immediate_accrued = loan_margin * notional * 0.25  # Quarterly accrual
                    immediate_total = immediate_principal_protection + immediate_accrued
                    immediate_premium = lcds_spread * notional * 0.25
                    immediate_pnl = immediate_total - immediate_premium
                    
                    st.write(f"• Principal protection: €{immediate_principal_protection:,.0f}")
                    st.write(f"• Accrued interest: €{immediate_accrued:,.0f}")
                    st.write(f"• Total protection: €{immediate_total:,.0f}")
                    st.write(f"• Net P&L: €{immediate_pnl:,.0f}")
                
            else:
                st.error("Cannot calculate cash flows")
        
        else:
            st.error("Cannot perform calculations without market data")
    
    with col2:
        # Charts and analysis
        if ois_df is not None and loan_default_prob_df is not None:
            # Loan credit analysis charts
            fig_loan_credit = plot_loan_credit_analysis(ois_df, loan_default_prob_df, selected_datetime, recovery_rate, loan_margin, maturity_date)
            st.pyplot(fig_loan_credit)
            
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
                                   'accrued_interest', 'total_protection_payment', 'net_payment', 
                                   'pv_premium', 'pv_protection', 'pv_net']
                    for col in numeric_cols:
                        display_df[col] = display_df[col].apply(lambda x: f"€{x:,.2f}")
                    
                    display_df['survival_probability'] = display_df['survival_probability'].apply(lambda x: f"{x*100:.3f}%")
                    display_df['cumulative_default_prob'] = display_df['cumulative_default_prob'].apply(lambda x: f"{x*100:.3f}%")
                    display_df['period_default_prob'] = display_df['period_default_prob'].apply(lambda x: f"{x*100:.4f}%")
                    display_df['ois_rate'] = display_df['ois_rate'].apply(lambda x: f"{x*100:.4f}%")
                    display_df['loan_credit_spread_bps'] = display_df['loan_credit_spread_bps'].apply(lambda x: f"{x:.1f}")
                    display_df['bond_equivalent_spread_bps'] = display_df['bond_equivalent_spread_bps'].apply(lambda x: f"{x:.1f}")
                    display_df['loan_margin'] = display_df['loan_margin'].apply(lambda x: f"{x*10000:.0f} bps")
                    
                    st.dataframe(display_df, use_container_width=True)
                    
                    # CSV Download
                    csv_data = cashflows_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Cash Flows as CSV",
                        data=csv_data,
                        file_name=f"LCDS_{selected_date}_{maturity_days}days.csv",
                        mime="text/csv"
                    )
        else:
            st.info("Charts will appear when market data is available")
    
    # Information section
    with st.expander("About Loan Credit Default Swaps (LCDS)"):
        st.markdown("""
        ### Loan Credit Default Swap (LCDS)
        
        An LCDS provides protection against the default of syndicated loans, with specific features different from bond CDS.
        
        **Structure:**
        - **Premium Leg:** Pay periodic premiums (LCDS spread)
        - **Protection Leg:** Receive protection for loan principal + accrued interest
        - **Settlement:** Cash settlement based on loan recovery auction
        - **Reference:** Syndicated loan default probability curve
        
        **Key Differences from Bond CDS:**
        
        **Higher Recovery Rates:**
        - Loans typically recover 60-80% vs 30-50% for bonds
        - Senior secured position in capital structure
        - Better creditor protections and covenants
        
        **Accrued Interest Protection:**
        - LCDS includes protection for accrued but unpaid interest
        - Significant feature for high-margin loans
        - Calculated as loan margin × time accrued
        
        **Loan-Specific Features:**
        - Reference to specific loan facilities
        - Physical settlement more common
        - Loan margin over EURIBOR/SOFR included
        
        **Market Applications:**
        
        **Loan Portfolio Hedging:**
        - Banks hedge loan book exposure
        - CLO managers hedge credit risk
        - Private credit funds risk management
        
        **Relative Value Trading:**
        - LCDS vs Bond CDS basis trading
        - Exploit recovery rate differences
        - Capital structure arbitrage
        
        **Credit Exposure Management:**
        - Reduce single-name concentration
        - Synthetic loan exposure creation
        - Portfolio diversification
        
        **Risk Factors:**
        - **Credit Risk:** Loan default by borrower
        - **Recovery Risk:** Actual vs assumed recovery rates
        - **Basis Risk:** LCDS vs underlying loan performance
        - **Liquidity Risk:** Less liquid than bond CDS
        - **Documentation Risk:** Loan-specific terms
        
        **Valuation Methodology:**
        - Model loan default probability over time
        - Include accrued interest in protection calculation
        - Use higher recovery rates than bonds
        - Discount using risk-free rate (OIS)
        
        **Settlement Process:**
        - **Cash:** Auction determines recovery rate
        - **Physical:** Deliver loans, receive par + accrued
        - **Hardwiring:** Pre-agreed recovery rate
        
        **Key Metrics:**
        - **All-in Spread:** Loan margin + credit spread
        - **Recovery Advantage:** Higher than bond recovery
        - **Accrued Interest:** Additional protection component
        - **Facility Type:** Term loan vs revolver characteristics
        """)
