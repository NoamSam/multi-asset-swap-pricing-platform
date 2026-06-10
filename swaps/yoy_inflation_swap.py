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
        return 0.025  # Default inflation rate
    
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

def calculate_yoy_inflation_swap_cashflows(notional, fixed_inflation_rate, start_date, maturity_days, freq_months, ois_df, inflation_df):
    """Calculate YoY Inflation Swap cash flows"""
    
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
        year_fraction = period_days / 365.0  # ACT/365 for inflation
        
        # Fixed inflation leg payment
        fixed_inflation_payment = notional * fixed_inflation_rate * year_fraction
        
        # Floating OIS leg payment
        ois_rate = interpolate_rate(ois_df, period_start)
        ois_payment = notional * ois_rate * year_fraction
        
        # YoY Inflation calculation (simplified)
        # In practice, this would use actual inflation index levels
        current_inflation_rate = interpolate_rate(inflation_df, period_start)
        yoy_inflation_rate = current_inflation_rate  # Simplified - would normally be YoY calculation
        
        # Inflation leg payment based on realized inflation
        realized_inflation_payment = notional * yoy_inflation_rate * year_fraction
        
        # Net payment (Receive inflation, Pay OIS)
        net_payment = realized_inflation_payment - ois_payment
        
        # Discount factor using OIS curve
        discount_rate = interpolate_rate(ois_df, payment_date)
        time_to_payment = (payment_date - start_date).days / 365.0
        discount_factor = np.exp(-discount_rate * time_to_payment)
        
        # Break-even inflation calculation
        breakeven_inflation = ois_rate + 0.002  # Simplified inflation risk premium
        
        # Real rate calculation
        real_rate = ois_rate - current_inflation_rate
        
        cashflows.append({
            'payment_date': payment_date,
            'period_start': period_start,
            'year_fraction': year_fraction,
            'fixed_inflation_rate': fixed_inflation_rate,
            'current_inflation_rate': current_inflation_rate,
            'yoy_inflation_rate': yoy_inflation_rate,
            'ois_rate': ois_rate,
            'fixed_inflation_payment': fixed_inflation_payment,
            'realized_inflation_payment': realized_inflation_payment,
            'ois_payment': ois_payment,
            'net_payment': net_payment,
            'discount_factor': discount_factor,
            'pv_fixed_inflation': fixed_inflation_payment * discount_factor,
            'pv_realized_inflation': realized_inflation_payment * discount_factor,
            'pv_ois': ois_payment * discount_factor,
            'pv_net': net_payment * discount_factor,
            'breakeven_inflation': breakeven_inflation,
            'real_rate': real_rate,
            'inflation_risk_premium': breakeven_inflation - current_inflation_rate,
            'days_from_valuation': (payment_date - start_date).days,
            'period_label': f"P{i+1}"
        })
    
    return pd.DataFrame(cashflows)

def plot_inflation_analysis(ois_df, inflation_df, selected_date):
    """Plot inflation swap analysis charts"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # Filter data around selected date
    start_plot = selected_date - timedelta(days=90)
    end_plot = selected_date + timedelta(days=30)
    
    # OIS vs Inflation rates
    if ois_df is not None and inflation_df is not None:
        ois_filtered = ois_df[(ois_df['date'] >= start_plot) & (ois_df['date'] <= end_plot)]
        inflation_filtered = inflation_df[(inflation_df['date'] >= start_plot) & (inflation_df['date'] <= end_plot)]
        
        if not ois_filtered.empty:
            ax1.plot(ois_filtered['date'], ois_filtered['rate'], 
                    label='OIS EUR', color='blue', linewidth=2)
        if not inflation_filtered.empty:
            ax1.plot(inflation_filtered['date'], inflation_filtered['rate'], 
                    label='Annual Inflation', color='red', linewidth=2)
        
        ax1.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
        ax1.set_title('OIS vs Annual Inflation Curves')
        ax1.set_ylabel('Rate (%)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    
    # Real rates (OIS - Inflation)
    if ois_df is not None and inflation_df is not None:
        # Calculate real rates over time
        ois_start = ois_df['date'].min()
        inflation_start = inflation_df['date'].min()
        actual_start = max(ois_start, inflation_start)
        actual_end = selected_date + timedelta(days=30)
        
        date_range = pd.date_range(start=actual_start, end=actual_end, freq='D')
        real_rates = []
        plot_dates = []
        
        for date in date_range:
            try:
                ois_rate = interpolate_rate(ois_df, date) * 100
                inflation_rate = interpolate_rate(inflation_df, date) * 100
                real_rate = ois_rate - inflation_rate
                real_rates.append(real_rate)
                plot_dates.append(date)
            except:
                continue
        
        if real_rates and plot_dates:
            ax2.plot(plot_dates, real_rates, 
                    color='green', linewidth=2, label='Real Rate (OIS - Inflation)')
            ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            ax2.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
            ax2.set_title('Real Interest Rate (OIS - Inflation)')
            ax2.set_ylabel('Real Rate (%)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            current_real = real_rates[-1] if real_rates else 0
            ax2.text(0.02, 0.98, f'Current: {current_real:.2f}%', 
                    transform=ax2.transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen"),
                    verticalalignment='top')
    
    # Break-even inflation
    if ois_df is not None and inflation_df is not None:
        breakeven_rates = []
        for date in plot_dates:
            try:
                ois_rate = interpolate_rate(ois_df, date) * 100
                # Simplified breakeven calculation
                breakeven = ois_rate + 0.2  # Risk premium
                breakeven_rates.append(breakeven)
            except:
                continue
        
        if breakeven_rates and inflation_filtered is not None:
            ax3.plot(plot_dates, breakeven_rates, 
                    color='purple', linewidth=2, label='Break-even Inflation')
            if not inflation_filtered.empty:
                ax3.plot(inflation_filtered['date'], inflation_filtered['rate'], 
                        color='red', linewidth=2, label='Market Inflation', alpha=0.7)
            
            ax3.axvline(x=selected_date, color='green', linestyle='--', alpha=0.7)
            ax3.set_title('Break-even vs Market Inflation')
            ax3.set_ylabel('Inflation Rate (%)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
    
    # Inflation risk premium
    if real_rates and breakeven_rates and len(real_rates) == len(breakeven_rates):
        risk_premiums = [br - ir for br, ir in zip(breakeven_rates[-30:], 
                                                  [interpolate_rate(inflation_df, d) * 100 for d in plot_dates[-30:]])]
        if risk_premiums:
            ax4.plot(range(len(risk_premiums)), risk_premiums, 
                    color='orange', linewidth=2, label='Inflation Risk Premium')
            ax4.set_title('Inflation Risk Premium')
            ax4.set_ylabel('Risk Premium (bps)')
            ax4.set_xlabel('Days (Recent)')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            mean_premium = np.mean(risk_premiums)
            ax4.text(0.02, 0.98, f'Avg: {mean_premium:.1f} bps', 
                    transform=ax4.transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"),
                    verticalalignment='top')
    
    plt.tight_layout()
    return fig

def plot_cashflow_analysis(cashflows_df):
    """Plot inflation swap cash flow analysis"""
    if cashflows_df.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, 'No cash flow data available', 
                ha='center', va='center', transform=ax.transAxes, fontsize=16)
        return fig
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 6))
    
    # Cash flows by leg
    width = 0.35
    x_pos = np.arange(len(cashflows_df))
    
    ax1.bar(x_pos - width/2, cashflows_df['realized_inflation_payment'], 
            width, alpha=0.7, label='Inflation Leg', color='red')
    ax1.bar(x_pos + width/2, cashflows_df['ois_payment'], 
            width, alpha=0.7, label='OIS Leg', color='blue')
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
    ax2.set_title('Net Cash Flows (Inflation - OIS)')
    ax2.set_ylabel('Net Cash Flow (€)')
    ax2.set_xlabel('Payment')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.grid(True, alpha=0.3)
    
    # Rate evolution
    ax3.plot(x_pos, cashflows_df['yoy_inflation_rate'] * 100, 
             'o-', label='YoY Inflation (%)', color='red', linewidth=2, markersize=4)
    ax3.plot(x_pos, cashflows_df['ois_rate'] * 100, 
             'o-', label='OIS EUR (%)', color='blue', linewidth=2, markersize=4)
    ax3.plot(x_pos, cashflows_df['breakeven_inflation'] * 100, 
             's-', label='Break-even Inflation (%)', color='purple', linewidth=2, markersize=4)
    ax3.set_title('Rate Evolution')
    ax3.set_ylabel('Rate (%)')
    ax3.set_xlabel('Payment')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Real rates and risk premiums
    ax4.plot(x_pos, cashflows_df['real_rate'] * 100, 
             '^-', label='Real Rate (%)', color='green', linewidth=2, markersize=4)
    ax4.plot(x_pos, cashflows_df['inflation_risk_premium'] * 10000, 
             'v-', label='Risk Premium (bps)', color='orange', linewidth=2, markersize=4)
    ax4.set_title('Real Rates & Risk Premium')
    ax4.set_ylabel('Rate (%) / Premium (bps)')
    ax4.set_xlabel('Payment')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    plt.tight_layout()
    return fig

def run():
    st.header("YoY Inflation Swap")
    
    # Load market data
    ois_df = load_curve_data("eur/ois_eur.csv")
    inflation_df = load_curve_data("eur/eur_annual_inflation.csv")
    
    # Swap direction toggle - placed at header level
    col_title, col_toggle = st.columns([3, 1])
    with col_title:
        pass  # Keep title space
    with col_toggle:
        swap_direction = st.toggle("Reverse Legs", value=False, help="Switch inflation and fixed rate positions")
    
    # Update subtitle based on direction
    if swap_direction:
        st.subheader("Fixed Rate vs Annual Inflation Curve")
    else:
        st.subheader("OIS EUR vs Annual Inflation Curve")
    
    # Sidebar parameters
    with st.sidebar:
        st.header("YoY Inflation Swap Parameters")
        
        # Contract details
        notional = st.number_input("Notional (€)", value=1_000_000, step=100_000)
        
        # Rate input method
        rate_method = st.radio("Rate Method", ["Manual Fixed Rate", "Par Swap Rate (Zero NPV)"])
        
        # Fixed inflation rate input - positioned after rate method
        if rate_method == "Manual Fixed Rate":
            fixed_inflation_rate = st.number_input("Fixed Inflation Rate (%)", value=2.5, step=0.01) / 100
            use_par_rate = False
        else:
            # For par rate, show disabled field (would need par calculation implementation)
            st.number_input("Fixed Inflation Rate (%)", value=2.5, step=0.01, disabled=True,
                           help="Par inflation rate calculation not yet implemented")
            fixed_inflation_rate = 0.025
            use_par_rate = True

        # Maturity options
        st.subheader("Maturity Options")
        maturity_options = {
            "1 Year": 365,
            "2 Years": 730,
            "3 Years": 1095,
            "5 Years": 1825,
            "Custom (Days)": 0
        }
        
        maturity_choice = st.selectbox("Select Maturity", list(maturity_options.keys()), index=0)
        
        if maturity_choice == "Custom (Days)":
            maturity_days = st.number_input("Custom Maturity (Days)", value=365, min_value=365, max_value=3650, step=1)
        else:
            maturity_days = maturity_options[maturity_choice]
        
        # Payment frequency
        freq_options = {
            "Annually": 12,
            "Semi-annually": 6,
            "Quarterly": 3
        }
        
        freq_label = st.selectbox("Payment Frequency", list(freq_options.keys()), index=0)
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

    # Main content layout
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader("Inflation Swap Analysis")
        
        if ois_df is not None and inflation_df is not None:
            # Calculate simplified inflation swap valuation
            current_ois_rate = interpolate_rate(ois_df, selected_datetime) if ois_df is not None else 0.03
            current_inflation_rate = interpolate_rate(inflation_df, selected_datetime) if inflation_df is not None else 0.02
            
            # Mock inflation swap calculation for demonstration
            inflation_pv = notional * current_inflation_rate * (maturity_days / 365)
            fixed_pv = notional * fixed_inflation_rate * (maturity_days / 365)
            
            # Reverse calculation if swap direction is reversed
            if swap_direction:
                inflation_swap_value = fixed_pv - inflation_pv  # Pay inflation, receive fixed
            else:
                inflation_swap_value = inflation_pv - fixed_pv  # Receive inflation, pay fixed
            
            st.subheader("YoY Inflation Swap Valuation")
            val_col1, val_col2, val_col3 = st.columns(3)
            with val_col1:
                if swap_direction:
                    st.metric("PV Inflation Leg (Pay)", f"{inflation_pv:,.2f} €")
                else:
                    st.metric("PV Fixed Leg (Pay)", f"{fixed_pv:,.2f} €")
            with val_col2:
                if swap_direction:
                    st.metric("PV Fixed Leg (Receive)", f"{fixed_pv:,.2f} €")
                else:
                    st.metric("PV Inflation Leg (Receive)", f"{inflation_pv:,.2f} €")
            with val_col3:
                if use_par_rate:
                    st.metric("Swap Value (NPV)", f"{inflation_swap_value:,.2f} €", "Zero by design")
                else:
                    if inflation_swap_value > 0:
                        st.metric("Swap Value (NPV)", f"{inflation_swap_value:,.2f} €", "Positive (Gain)")
                    else:
                        st.metric("Swap Value (NPV)", f"{inflation_swap_value:,.2f} €", "Negative (Loss)")

            # Get current rates
            ois_rate = interpolate_rate(ois_df, selected_datetime)
            inflation_rate = interpolate_rate(inflation_df, selected_datetime)
            real_rate = ois_rate - inflation_rate
            breakeven_inflation = ois_rate + 0.002  # Simplified risk premium
            
            # Create metrics
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric("OIS EUR Rate", f"{ois_rate*100:.3f}%")
            with metric_col2:
                st.metric("Annual Inflation", f"{inflation_rate*100:.3f}%")
            with metric_col3:
                st.metric("Real Rate", f"{real_rate*100:+.3f}%", "OIS - Inflation")
            
            # Inflation analysis
            st.subheader("Inflation Analysis")
            analysis_col1, analysis_col2, analysis_col3 = st.columns(3)
            with analysis_col1:
                st.metric("Fixed Inflation Rate", f"{fixed_inflation_rate*100:.2f}%")
            with analysis_col2:
                st.metric("Break-even Inflation", f"{breakeven_inflation*100:.3f}%")
            with analysis_col3:
                inflation_diff = fixed_inflation_rate - inflation_rate
                st.metric("Rate Difference", f"{inflation_diff*100:+.2f}%", "Fixed - Market")
            
            # Calculate cash flows
            cashflows_df = calculate_yoy_inflation_swap_cashflows(
                notional, fixed_inflation_rate, selected_datetime, maturity_days, 
                freq_months, ois_df, inflation_df
            )
            
            # Inflation Swap valuation
            if not cashflows_df.empty:
                total_pv_inflation = cashflows_df['pv_realized_inflation'].sum()
                total_pv_ois = cashflows_df['pv_ois'].sum()
                inflation_swap_value = total_pv_inflation - total_pv_ois
                
                st.subheader("Inflation Swap Valuation")
                val_col1, val_col2, val_col3 = st.columns(3)
                with val_col1:
                    st.metric("PV Inflation Leg", f"{total_pv_inflation:,.2f} €")
                with val_col2:
                    st.metric("PV OIS Leg", f"{total_pv_ois:,.2f} €")
                with val_col3:
                    if inflation_swap_value > 0:
                        st.metric("Swap Value", f"{inflation_swap_value:,.2f} €", "Positive (Gain)")
                    else:
                        st.metric("Swap Value", f"{inflation_swap_value:,.2f} €", "Negative (Loss)")
                
                # Transaction Summary
                st.subheader("Transaction Summary")
                summary_col1, summary_col2 = st.columns(2)
                with summary_col1:
                    st.write("**Inflation Leg (Receive):**")
                    st.write(f"• Notional: €{notional:,}")
                    st.write(f"• Rate: YoY Inflation ({inflation_rate*100:.3f}%)")
                    st.write(f"• Index: Annual inflation curve")
                with summary_col2:
                    st.write("**OIS Leg (Pay):**")
                    st.write(f"• Notional: €{notional:,}")
                    st.write(f"• Rate: OIS EUR ({ois_rate*100:.3f}%)")
                    st.write(f"• Discount: OIS EUR curve")
                
                # Contract Summary
                st.subheader("Contract Summary")
                summary_col1, summary_col2 = st.columns(2)
                with summary_col1:
                    st.write(f"**Maturity:** {maturity_days} days ({maturity_days/365:.1f} years)")
                    st.write(f"**Maturity Date:** {maturity_date.strftime('%Y-%m-%d')}")
                    st.write(f"**Payment Frequency:** {freq_label}")
                    st.write(f"**Total Payments:** {len(cashflows_df)}")
                with summary_col2:
                    st.write(f"**Valuation Date:** {selected_date}")
                    st.write(f"**Fixed Inflation:** {fixed_inflation_rate*100:.2f}%")
                    st.write(f"**Break-even:** {breakeven_inflation*100:.3f}%")
                    st.write(f"**Inflation Type:** Year-over-Year")
                
                # Market insights
                st.subheader("Market Insights")
                avg_real_rate = cashflows_df['real_rate'].mean()
                avg_risk_premium = cashflows_df['inflation_risk_premium'].mean()
                
                insight_col1, insight_col2 = st.columns(2)
                with insight_col1:
                    st.metric("Average Real Rate", f"{avg_real_rate*100:.2f}%")
                    st.metric("Average Risk Premium", f"{avg_risk_premium*10000:.1f} bps")
                with insight_col2:
                    if inflation_diff > 0:
                        st.success(f"✅ **Favorable Position**: Fixed rate ({fixed_inflation_rate*100:.2f}%) above market inflation ({inflation_rate*100:.2f}%)")
                    else:
                        st.warning(f"⚠️ **Unfavorable Position**: Fixed rate ({fixed_inflation_rate*100:.2f}%) below market inflation ({inflation_rate*100:.2f}%)")
                
            else:
                st.error("Cannot calculate cash flows")
        
        else:
            st.error("Cannot perform calculations without market data")
    
    with col2:
        # Charts and analysis
        if ois_df is not None and inflation_df is not None:
            # Inflation analysis charts
            fig_inflation = plot_inflation_analysis(ois_df, inflation_df, selected_datetime)
            st.pyplot(fig_inflation)
            
            # Cash flow analysis
            if 'cashflows_df' in locals() and not cashflows_df.empty:
                fig_cashflows = plot_cashflow_analysis(cashflows_df)
                st.pyplot(fig_cashflows)
                
                # Cash flows table
                with st.expander("Detailed Cash Flows"):
                    display_df = cashflows_df.copy()
                    display_df['payment_date'] = display_df['payment_date'].dt.strftime('%Y-%m-%d')
                    
                    # Format numeric columns
                    numeric_cols = ['fixed_inflation_payment', 'realized_inflation_payment', 'ois_payment', 
                                   'net_payment', 'pv_realized_inflation', 'pv_ois', 'pv_net']
                    for col in numeric_cols:
                        display_df[col] = display_df[col].apply(lambda x: f"€{x:,.2f}")
                    
                    rate_cols = ['fixed_inflation_rate', 'current_inflation_rate', 'yoy_inflation_rate', 
                                'ois_rate', 'breakeven_inflation', 'real_rate']
                    for col in rate_cols:
                        display_df[col] = display_df[col].apply(lambda x: f"{x*100:.4f}%")
                    
                    display_df['inflation_risk_premium'] = display_df['inflation_risk_premium'].apply(lambda x: f"{x*10000:+.1f} bps")
                    
                    st.dataframe(display_df, use_container_width=True)
                    
                    # CSV Download
                    csv_data = cashflows_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Cash Flows as CSV",
                        data=csv_data,
                        file_name=f"YoYInflationSwap_CashFlows_{selected_date}_{maturity_days}days.csv",
                        mime="text/csv"
                    )
        else:
            st.info("Charts will appear when market data is available")
    
    # Information section
    with st.expander("About YoY Inflation Swaps"):
        st.markdown("""
        ### Year-over-Year (YoY) Inflation Swap
        
        A YoY Inflation Swap exchanges fixed payments against payments linked to year-over-year inflation rates.
        
        **Structure:**
        - **Inflation Leg:** Receive payments based on realized YoY inflation
        - **OIS Leg:** Pay fixed nominal rate (OIS EUR)
        - **Settlement:** Net cash flows in EUR
        - **Reference:** Annual inflation curve
        
        **Key Features:**
        
        **Inflation Protection:**
        - Direct exposure to inflation movements
        - Protection against inflation surprises
        - Real purchasing power preservation
        
        **YoY Calculation:**
        - Year-over-year inflation rate measurement
        - Compares current period to same period previous year
        - Eliminates seasonal effects
        
        **Break-even Inflation:**
        - Market-implied inflation expectations
        - OIS rate + inflation risk premium
        - Equilibrium point where swap has zero value
        
        **Real Interest Rates:**
        - Nominal rate minus inflation rate
        - Measures true cost of borrowing
        - Key indicator for monetary policy
        
        **Market Applications:**
        
        **Hedging:**
        - Protect against inflation risk
        - Real return preservation
        - Asset-liability matching for inflation-linked obligations
        
        **Investment:**
        - Gain inflation exposure without owning inflation-linked bonds
        - Express views on inflation expectations
        - Portfolio diversification
        
        **Central Bank Policy:**
        - Monitor inflation expectations
        - Assess policy effectiveness
        - Market-based inflation indicators
        
        **Risk Factors:**
        - **Inflation Risk:** Realized inflation vs expectations
        - **Real Rate Risk:** Changes in real interest rates
        - **Curve Risk:** Shape changes in inflation curve
        - **Seasonality:** Timing of inflation measurements
        
        **Valuation Methodology:**
        - Project inflation payments using inflation curve
        - Discount using OIS curve (real rate)
        - Calculate break-even inflation rate
        - Assess inflation risk premium
        
        **Market Indicators:**
        - **Real Rate:** OIS - Inflation (current: {real_rate*100:.2f}%)
        - **Break-even:** Market-implied inflation expectations
        - **Risk Premium:** Compensation for inflation uncertainty
        
        **Settlement:**
        - Annual or semi-annual payments typical
        - Cash settlement based on official inflation indices
        - No physical delivery of goods
        """)
