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
    """Interpolate commodity price for a specific date"""
    if df is None or df.empty:
        return 100.0
    
    target_date = pd.to_datetime(target_date)
    
    if target_date <= df['date'].iloc[0]:
        return df['rate'].iloc[0]  # Using 'rate' column for price data
    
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

def get_commodity_info(commodity_type):
    """Get commodity-specific information"""
    commodity_configs = {
        "Natural Gas": {
            "curve_file": "commodities/nymex_gas.csv",
            "ois_curve": "usd/usd_ois.csv",
            "currency": "USD",
            "unit": "MMBtu",
            "exchange": "NYMEX",
            "contract_size": 10000,
            "typical_price": 3.50
        },
        "Crude Oil (WTI)": {
            "curve_file": "commodities/gas_oil.csv",  # Using available oil data
            "ois_curve": "usd/usd_ois.csv",
            "currency": "USD",
            "unit": "barrel",
            "exchange": "NYMEX",
            "contract_size": 1000,
            "typical_price": 75.0
        },
        "Crude Oil (Brent)": {
            "curve_file": "commodities/gas_oil.csv",  # Using available oil data
            "ois_curve": "usd/usd_ois.csv",
            "currency": "USD",
            "unit": "barrel",
            "exchange": "ICE",
            "contract_size": 1000,
            "typical_price": 78.0
        },
        "Electricity": {
            "curve_file": "commodities/electricity_eex.csv",
            "ois_curve": "eur/ois_eur.csv",
            "currency": "EUR",
            "unit": "MWh",
            "exchange": "EEX",
            "contract_size": 1,
            "typical_price": 85.0
        },
        "Wheat": {
            "curve_file": "commodities/wheat.csv",
            "ois_curve": "usd/usd_ois.csv",
            "currency": "USD",
            "unit": "bushel",
            "exchange": "CBOT",
            "contract_size": 5000,
            "typical_price": 6.50
        },
        "Corn": {
            "curve_file": "commodities/corn.csv",
            "ois_curve": "usd/usd_ois.csv",
            "currency": "USD",
            "unit": "bushel",
            "exchange": "CBOT",
            "contract_size": 5000,
            "typical_price": 4.75
        },
        "CO₂ Emissions": {
            "curve_file": "commodities/co2_ets.csv",
            "ois_curve": "eur/ois_eur.csv",
            "currency": "EUR",
            "unit": "tonne CO₂",
            "exchange": "ICE",
            "contract_size": 1000,
            "typical_price": 85.0
        },
        "Gold": {
            "curve_file": "commodities/gold_lme.csv",
            "ois_curve": "usd/usd_ois.csv",
            "currency": "USD",
            "unit": "troy oz",
            "exchange": "LME/COMEX",
            "contract_size": 100,
            "typical_price": 2000.0
        },
        "Silver": {
            "curve_file": "commodities/silver_lme.csv",
            "ois_curve": "usd/usd_ois.csv",
            "currency": "USD",
            "unit": "troy oz",
            "exchange": "LME/COMEX",
            "contract_size": 5000,
            "typical_price": 25.0
        },
        "Copper": {
            "curve_file": "commodities/copper_lme.csv",
            "ois_curve": "usd/usd_ois.csv",
            "currency": "USD",
            "unit": "tonne",
            "exchange": "LME",
            "contract_size": 25,
            "typical_price": 8500.0
        }
    }
    return commodity_configs.get(commodity_type, commodity_configs["Natural Gas"])

def calculate_par_commodity_price(notional_quantity, commodity_type, start_date, maturity_days, freq_months, ois_df, commodity_df):
    """Calculate the par commodity price that makes PV(Fixed) = PV(Floating)"""
    
    # Generate payment dates
    freq_days = int(freq_months * 30.44)
    total_payments = int(maturity_days / freq_days)
    
    payment_dates = [
        start_date + timedelta(days=freq_days * (i + 1))
        for i in range(total_payments)
    ]
    
    pv_floating_cashflows = 0
    pv_quantity_factor = 0
    
    for i, payment_date in enumerate(payment_dates):
        # Period calculation
        period_start = start_date if i == 0 else payment_dates[i-1]
        period_days = (payment_date - period_start).days
        year_fraction = period_days / 365.0
        
        # Floating price (commodity forward)
        floating_price = interpolate_price(commodity_df, payment_date)
        floating_payment = notional_quantity * floating_price
        
        # Discount factor using appropriate OIS curve
        ois_rate = interpolate_rate(ois_df, payment_date)
        time_to_payment = (payment_date - start_date).days / 365.0
        discount_factor = np.exp(-ois_rate * time_to_payment)
        
        # Accumulate PV of floating cashflows
        pv_floating_cashflows += floating_payment * discount_factor
        
        # Accumulate quantity factor (for fixed leg)
        pv_quantity_factor += notional_quantity * discount_factor
    
    # Par commodity price calculation
    par_commodity_price = pv_floating_cashflows / pv_quantity_factor if pv_quantity_factor > 0 else 0
    
    return par_commodity_price, pv_floating_cashflows, pv_quantity_factor

def calculate_commodity_swap_cashflows(notional_quantity, fixed_price, commodity_type, start_date, 
                                     maturity_days, freq_months, ois_df, commodity_df, use_par_price=False):
    """Calculate commodity swap cash flows"""
    
    # Calculate par price first
    par_price, pv_floating_total, quantity_factor = calculate_par_commodity_price(
        notional_quantity, commodity_type, start_date, maturity_days, freq_months, ois_df, commodity_df
    )
    
    # Use par price if requested, otherwise use input fixed price
    actual_fixed_price = par_price if use_par_price else fixed_price
    
    # Get commodity configuration
    config = get_commodity_info(commodity_type)
    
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
        
        # Floating price (commodity forward)
        floating_price = interpolate_price(commodity_df, payment_date)
        
        # Fixed and floating payments (using actual fixed price)
        fixed_payment = notional_quantity * actual_fixed_price
        floating_payment = notional_quantity * floating_price
        
        # Net payment (Receive floating, Pay fixed)
        net_payment = floating_payment - fixed_payment
        
        # Discount factor using appropriate OIS curve
        ois_rate = interpolate_rate(ois_df, payment_date)
        time_to_payment = (payment_date - start_date).days / 365.0
        discount_factor = np.exp(-ois_rate * time_to_payment)
        
        # Price volatility estimate (simplified)
        price_volatility = abs(floating_price - actual_fixed_price) / actual_fixed_price if actual_fixed_price > 0 else 0
        
        # Convenience yield (storage cost - convenience benefit)
        convenience_yield = ois_rate * 0.5  # Simplified estimate
        
        cashflows.append({
            'payment_date': payment_date,
            'period_start': period_start,
            'year_fraction': year_fraction,
            'fixed_price': actual_fixed_price,
            'floating_price': floating_price,
            'fixed_payment': fixed_payment,
            'floating_payment': floating_payment,
            'net_payment': net_payment,
            'discount_factor': discount_factor,
            'ois_rate': ois_rate,
            'pv_fixed': fixed_payment * discount_factor,
            'pv_floating': floating_payment * discount_factor,
            'pv_net': net_payment * discount_factor,
            'price_volatility': price_volatility,
            'convenience_yield': convenience_yield,
            'price_difference': floating_price - actual_fixed_price,
            'price_return': (floating_price - actual_fixed_price) / actual_fixed_price if actual_fixed_price > 0 else 0,
            'par_price': par_price,  # Include par price for reference
            'actual_fixed_price': actual_fixed_price,
            'days_from_valuation': (payment_date - start_date).days,
            'period_label': f"P{i+1}"
        })
    
    return pd.DataFrame(cashflows), par_price, pv_floating_total, quantity_factor

def plot_commodity_analysis(ois_df, commodity_df, selected_date, commodity_type, fixed_price, maturity_date):
    """Plot commodity swap analysis charts for the entire contract duration"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    config = get_commodity_info(commodity_type)
    
    # Filter data for the entire contract duration
    start_plot = selected_date - timedelta(days=30)  # Small buffer before valuation
    end_plot = maturity_date + timedelta(days=30)    # Small buffer after maturity
    
    # Commodity price evolution for contract duration
    if commodity_df is not None:
        commodity_filtered = commodity_df[(commodity_df['date'] >= start_plot) & (commodity_df['date'] <= end_plot)]
        
        if not commodity_filtered.empty:
            ax1.plot(commodity_filtered['date'], commodity_filtered['rate'], 
                    label=f'{commodity_type} Forward', color='green', linewidth=2)
            ax1.axhline(y=fixed_price, color='red', linestyle='--', alpha=0.7, 
                       label=f'Fixed Price: {fixed_price:.2f}')
            ax1.axvline(x=selected_date, color='blue', linestyle='--', alpha=0.7,
                       label=f'Valuation: {selected_date.strftime("%Y-%m-%d")}')
            ax1.set_title(f'{commodity_type} Forward Curve (Contract Duration)')
            ax1.set_ylabel(f'Price ({config["currency"]}/{config["unit"]})')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
    
    # OIS rates for contract duration
    if ois_df is not None:
        ois_filtered = ois_df[(ois_df['date'] >= start_plot) & (ois_df['date'] <= end_plot)]
        
        if not ois_filtered.empty:
            ax2.plot(ois_filtered['date'], ois_filtered['rate'], 
                    label=f'OIS {config["currency"]} (%)', color='blue', linewidth=2)
            ax2.axvline(x=selected_date, color='blue', linestyle='--', alpha=0.7)
            ax2.set_title(f'OIS {config["currency"]} Curve (Contract Duration)')
            ax2.set_ylabel('Rate (%)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
    
    # Price vs fixed comparison
    if commodity_df is not None:
        current_price = interpolate_price(commodity_df, selected_date)
        forward_prices = []
        forward_dates = []
        
        for days_ahead in range(0, 365, 30):
            future_date = selected_date + timedelta(days=days_ahead)
            if future_date <= commodity_df['date'].max():
                price = interpolate_price(commodity_df, future_date)
                forward_prices.append(price)
                forward_dates.append(future_date)
        
        if forward_prices:
            months_ahead = [(d - selected_date).days / 30.44 for d in forward_dates]
            ax3.plot(months_ahead, forward_prices, 'o-', 
            label='Forward Curve', color='green', linewidth=2)
            ax3.axhline(y=fixed_price, color='red', linestyle='--', 
            label=f'Fixed Price: {fixed_price:.2f}', linewidth=2)
            ax3.set_title('Forward Curve vs Fixed Price')
            ax3.set_ylabel(f'Price ({config["currency"]}/{config["unit"]})')
            ax3.set_xlabel('Months Forward')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
    
    # Commodity-specific metrics
    current_commodity_price = interpolate_price(commodity_df, selected_date) if commodity_df is not None else config["typical_price"]
    current_ois_rate = interpolate_rate(ois_df, selected_date) if ois_df is not None else 0.03
    
    # Storage cost and convenience yield analysis
    storage_cost = current_ois_rate + 0.02  # Risk-free rate + storage premium
    convenience_yield = current_ois_rate * 0.5  # Simplified
    
    categories = ['Storage Cost', 'Convenience Yield', 'Net Carry Cost']
    values = [storage_cost * 100, convenience_yield * 100, (storage_cost - convenience_yield) * 100]
    colors = ['red', 'green', 'blue']
    
    bars = ax4.bar(categories, values, color=colors, alpha=0.7)
    ax4.set_title('Commodity Carry Costs')
    ax4.set_ylabel('Cost/Yield (%)')
    
    # Add value labels
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.2f}%', ha='center', va='bottom')
    
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def plot_cashflow_analysis(cashflows_df, commodity_type):
    """Plot commodity swap cash flow analysis"""
    if cashflows_df.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, 'No cash flow data available', 
                ha='center', va='center', transform=ax.transAxes, fontsize=16)
        return fig
    
    config = get_commodity_info(commodity_type)
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 6))
    
    # Cash flows by component
    width = 0.35
    x_pos = np.arange(len(cashflows_df))
    
    ax1.bar(x_pos - width/2, cashflows_df['floating_payment'], 
            width, alpha=0.7, label='Floating (Forward)', color='green')
    ax1.bar(x_pos + width/2, cashflows_df['fixed_payment'], 
            width, alpha=0.7, label='Fixed Payment', color='red')
    ax1.set_title(f'{commodity_type} Swap Cash Flows')
    ax1.set_ylabel(f'Cash Flow ({config["currency"]})')
    ax1.set_xlabel('Payment')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Net cash flows
    net_payments = cashflows_df['net_payment'].values
    colors = ['green' if x > 0 else 'red' for x in net_payments]
    ax2.bar(x_pos, net_payments, color=colors, alpha=0.7)
    ax2.set_title('Net Cash Flows (Floating - Fixed)')
    ax2.set_ylabel(f'Net Cash Flow ({config["currency"]})')
    ax2.set_xlabel('Payment')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.grid(True, alpha=0.3)
    
    # Price evolution
    ax3.plot(x_pos, cashflows_df['floating_price'], 
             'o-', label=f'Forward Price ({config["unit"]})', color='green', linewidth=2, markersize=4)
    ax3.plot(x_pos, cashflows_df['fixed_price'], 
             's-', label=f'Fixed Price ({config["unit"]})', color='red', linewidth=2, markersize=4)
    ax3.set_title('Price Evolution')
    ax3.set_ylabel(f'Price ({config["currency"]}/{config["unit"]})')
    ax3.set_xlabel('Payment')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Returns and volatility
    ax4.plot(x_pos, cashflows_df['price_return'] * 100, 
             '^-', label='Price Return (%)', color='purple', linewidth=2, markersize=4)
    ax4.plot(x_pos, cashflows_df['ois_rate'] * 100, 
             'v-', label=f'OIS {config["currency"]} (%)', color='blue', linewidth=2, markersize=4)
    ax4.set_title('Returns & Discount Rate')
    ax4.set_ylabel('Rate/Return (%)')
    ax4.set_xlabel('Payment')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f"P{i+1}" for i in range(len(cashflows_df))], rotation=45)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    plt.tight_layout()
    return fig

def run():
    st.header("Raw Materials Swap")
    
    # Swap direction toggle - placed at header level
    col_title, col_toggle = st.columns([3, 1])
    with col_title:
        st.subheader("Commodity Forward Curves vs OIS Rates")
    with col_toggle:
        swap_direction = st.toggle("Reverse Legs", value=False, help="Switch commodity and fixed price positions")
    
    # Sidebar parameters
    with st.sidebar:
        st.header("Commodity Swap Parameters")
        
        # Commodity selection
        st.subheader("Commodity Selection")
        commodity_type = st.selectbox("Select Commodity", [
            "Natural Gas",
            "Crude Oil (WTI)",
            "Crude Oil (Brent)", 
            "Electricity",
            "Wheat",
            "Corn",
            "CO₂ Emissions",
            "Gold",
            "Silver",
            "Copper"
        ])
        
        # Get commodity configuration
        config = get_commodity_info(commodity_type)
        
        # Load market data based on selection
        commodity_df = load_curve_data(config["curve_file"])
        ois_df = load_curve_data(config["ois_curve"])
        
        # Contract details
        st.subheader("Contract Structure")
        notional_quantity = st.number_input(f"Quantity ({config['unit']})", value=config["contract_size"], step=config["contract_size"]//10)
        
        # Rate input method
        rate_method = st.radio("Rate Method", ["Manual Fixed Rate", "Par Swap Rate (Zero NPV)"])
        
        # Fixed Price input - positioned right after Rate Method
        if rate_method == "Manual Fixed Rate":
            fixed_price = st.number_input(f"Fixed Price ({config['currency']}/{config['unit']})", value=config["typical_price"], step=0.01)
            use_par_price = False
        else:
            # For par price, we'll show a placeholder that gets updated later
            fixed_price_placeholder = st.empty()
            use_par_price = True
            fixed_price = config["typical_price"]  # Temporary value, will be updated
        
        # Display commodity info
        st.info(f"**Exchange**: {config['exchange']}\n**Currency**: {config['currency']}\n**Unit**: {config['unit']}")
        
        # Maturity options
        st.subheader("Maturity Options")
        maturity_options = {
            "3 Months": 90,
            "6 Months": 180,
            "1 Year (Standard)": 365,
            "18 Months": 545,
            "2 Years": 730,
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
        if commodity_df is not None:
            min_date = commodity_df['date'].min().date()
            max_date = commodity_df['date'].max().date()
            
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
        
        # Update par price display if Par Swap Rate is selected
        if rate_method == "Par Swap Rate (Zero NPV)" and commodity_df is not None and ois_df is not None:
            # Calculate par price with current parameters
            calculated_par_price, _, _ = calculate_par_commodity_price(
                notional_quantity, commodity_type, selected_datetime, maturity_days, freq_months, ois_df, commodity_df
            )
            
            # Update the placeholder with the calculated par price
            with fixed_price_placeholder.container():
                st.number_input(f"Fixed Price ({config['currency']}/{config['unit']})", 
                               value=calculated_par_price, 
                               step=0.01, 
                               disabled=True, 
                               key="par_price_display",
                               help="Automatically calculated par price for zero NPV")
            fixed_price = calculated_par_price
        
        # Check for extrapolation needs
        if commodity_df is not None and ois_df is not None:
            commodity_max_date = commodity_df['date'].max()
            ois_max_date = ois_df['date'].max()
            curve_max_date = min(commodity_max_date, ois_max_date)
            
            if maturity_date > curve_max_date:
                days_beyond = (maturity_date - curve_max_date).days
                extrapolated_commodity_price = commodity_df['rate'].iloc[-1]
                extrapolated_ois_rate = ois_df['rate'].iloc[-1]
                
                st.warning(f"⚠️ **Extrapolation Required**: Contract extends {days_beyond} days beyond available data ({curve_max_date.strftime('%Y-%m-%d')})")
                st.info(f"📊 **Extrapolated Values**: {commodity_type} = {extrapolated_commodity_price:.2f} {config['currency']}, OIS {config['currency']} = {extrapolated_ois_rate:.3f}% (constant from last available data)")
                
                coverage_pct = ((maturity_days - days_beyond) / maturity_days) * 100
                st.info(f"📈 **Data Coverage**: {coverage_pct:.1f}% of contract duration has actual market data")

    # Main content layout
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.subheader(f"{commodity_type} Swap Analysis")
        
        if commodity_df is not None and ois_df is not None:
            # Get current rates and prices
            current_price = interpolate_price(commodity_df, selected_datetime)
            ois_rate = interpolate_rate(ois_df, selected_datetime)
            
            # Calculate cash flows with par price information
            cashflows_df, par_price, pv_floating_total, quantity_factor = calculate_commodity_swap_cashflows(
                notional_quantity, fixed_price, commodity_type, selected_datetime, 
                maturity_days, freq_months, ois_df, commodity_df, use_par_price
            )
            
            # Display current market prices and par price
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            with metric_col1:
                st.metric(f"Current Forward Price", f"{current_price:.2f} {config['currency']}")
            with metric_col2:
                st.metric(f"Fixed Price", f"{fixed_price:.2f} {config['currency']}")
            with metric_col3:
                st.metric(f"Par Commodity Price", f"{par_price:.2f} {config['currency']}", "Zero NPV Price")
            
            # Show price differential analysis
            if not use_par_price:
                price_diff_abs = fixed_price - par_price
                price_diff_pct = (price_diff_abs / par_price) * 100 if par_price > 0 else 0
                if price_diff_pct > 1:
                    price_status = "Above Par (Payer pays premium)"
                elif price_diff_pct < -1:
                    price_status = "Below Par (Receiver pays premium)"
                else:
                    price_status = "Near Par (Fair value)"
                
                st.info(f"💡 **Price Analysis**: Fixed price ({fixed_price:.2f}) vs Par price ({par_price:.2f}) = {price_diff_abs:+.2f} {config['currency']} ({price_diff_pct:+.1f}%). {price_status}")
            
            # Swap structure
            st.subheader("Swap Structure")
            structure_col1, structure_col2, structure_col3 = st.columns(3)
            with structure_col1:
                st.metric("Commodity", commodity_type)
            with structure_col2:
                st.metric("Quantity", f"{notional_quantity:,} {config['unit']}")
            with structure_col3:
                st.metric(f"OIS {config['currency']} Rate", f"{ois_rate*100:.3f}%")
            
            # Commodity Swap valuation
            if not cashflows_df.empty:
                total_pv_floating = cashflows_df['pv_floating'].sum()
                total_pv_fixed = cashflows_df['pv_fixed'].sum()
                
                # Reverse calculation if swap direction is reversed
                if swap_direction:
                    commodity_swap_value = total_pv_fixed - total_pv_floating
                else:
                    commodity_swap_value = total_pv_floating - total_pv_fixed
                
                st.subheader("Commodity Swap Valuation")
                val_col1, val_col2, val_col3 = st.columns(3)
                with val_col1:
                    if swap_direction:
                        st.metric("PV Fixed Leg (Receive)", f"{total_pv_fixed:,.2f} {config['currency']}")
                    else:
                        st.metric("PV Floating Leg (Receive)", f"{total_pv_floating:,.2f} {config['currency']}")
                with val_col2:
                    if swap_direction:
                        st.metric("PV Floating Leg (Pay)", f"{total_pv_floating:,.2f} {config['currency']}")
                    else:
                        st.metric("PV Fixed Leg (Pay)", f"{total_pv_fixed:,.2f} {config['currency']}")
                with val_col3:
                    if use_par_price:
                        st.metric("Swap Value (NPV)", f"{commodity_swap_value:,.2f} {config['currency']}", "Zero by design")
                    else:
                        if commodity_swap_value > 0:
                            st.metric("Swap Value (NPV)", f"{commodity_swap_value:,.2f} {config['currency']}", "Positive (Gain)")
                        else:
                            st.metric("Swap Value (NPV)", f"{commodity_swap_value:,.2f} {config['currency']}", "Negative (Loss)")
                
                # Transaction Summary
                st.subheader("Transaction Summary")
                actual_price = cashflows_df['actual_fixed_price'].iloc[0] if not cashflows_df.empty else fixed_price
                summary_col1, summary_col2 = st.columns(2)
                with summary_col1:
                    st.write("**Floating Leg (Receive):**")
                    st.write(f"• Commodity: {commodity_type}")
                    st.write(f"• Quantity: {notional_quantity:,} {config['unit']}")
                    st.write(f"• Price: Forward curve")
                    st.write(f"• Exchange: {config['exchange']}")
                with summary_col2:
                    st.write("**Fixed Leg (Pay):**")
                    st.write(f"• Fixed Price: {actual_price:.2f} {config['currency']}")
                    st.write(f"• Payment Frequency: {freq_label}")
                    st.write(f"• Maturity: {maturity_date.strftime('%Y-%m-%d')}")
                    st.write(f"• Rate Method: {rate_method}")

    with col2:
        # Charts and analysis
        if commodity_df is not None and ois_df is not None:
            # Commodity analysis charts
            fig_commodity = plot_commodity_analysis(ois_df, commodity_df, selected_datetime, commodity_type, fixed_price, maturity_date)
            st.pyplot(fig_commodity)
            
            # Cash flow analysis
            if 'cashflows_df' in locals() and not cashflows_df.empty:
                fig_cashflows = plot_cashflow_analysis(cashflows_df, commodity_type)
                st.pyplot(fig_cashflows)
                
                # Cash flows table
                with st.expander("Detailed Cash Flows"):
                    display_df = cashflows_df.copy()
                    display_df['payment_date'] = display_df['payment_date'].dt.strftime('%Y-%m-%d')
                    
                    # Format numeric columns
                    numeric_cols = ['fixed_payment', 'floating_payment', 'net_payment', 
                                   'pv_fixed', 'pv_floating', 'pv_net']
                    for col in numeric_cols:
                        display_df[col] = display_df[col].apply(lambda x: f"{x:,.2f} {config['currency']}")
                    
                    display_df['fixed_price'] = display_df['fixed_price'].apply(lambda x: f"{x:.2f}")
                    display_df['floating_price'] = display_df['floating_price'].apply(lambda x: f"{x:.2f}")
                    display_df['price_difference'] = display_df['price_difference'].apply(lambda x: f"{x:+.2f}")
                    display_df['price_return'] = display_df['price_return'].apply(lambda x: f"{x*100:+.2f}%")
                    display_df['ois_rate'] = display_df['ois_rate'].apply(lambda x: f"{x*100:.4f}%")
                    
                    st.dataframe(display_df, use_container_width=True)
                    
                    # CSV Download
                    csv_data = cashflows_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Cash Flows as CSV",
                        data=csv_data,
                        file_name=f"CommoditySwap_{commodity_type.replace(' ', '_')}_{selected_date}_{maturity_days}days.csv",
                        mime="text/csv"
                    )
        else:
            st.info("Charts will appear when market data is available")
    
    # Information section
    with st.expander("About Raw Materials Swaps"):
        st.markdown(f"""
        ### Raw Materials Swap - {commodity_type}
        
        A commodity swap exchanges fixed payments against floating payments based on commodity forward prices.
        
        **Structure:**
        - **Floating Leg:** Receive payments based on {commodity_type} forward prices
        - **Fixed Leg:** Pay fixed price per unit of commodity
        - **Settlement:** Cash settlement based on price differences
        - **Reference:** {config['exchange']} forward curve
        
        **Current Configuration:**
        - **Commodity:** {commodity_type}
        - **Unit:** {config['unit']}
        - **Exchange:** {config['exchange']}
        - **Currency:** {config['currency']}
        - **Quantity:** {notional_quantity:,} {config['unit']}
        
        **Key Features:**
        
        **Price Risk Management:**
        - Hedge commodity price exposure
        - Lock in future prices without physical delivery
        - Manage procurement/sales price volatility
        
        **Market Applications:**
        
        **Producers:**
        - Hedge future production at fixed prices
        - Manage revenue volatility
        - Financial planning and budgeting
        
        **Consumers:**
        - Lock in input costs
        - Budget certainty for raw materials
        - Hedge against price spikes
        
        **Investors:**
        - Gain commodity exposure without storage
        - Portfolio diversification
        - Inflation hedging
        
        **Risk Factors:**
        - **Price Risk:** Commodity price movements
        - **Basis Risk:** Forward vs spot price differences
        - **Storage Risk:** Storage and transportation costs
        - **Seasonality:** Seasonal price patterns
        - **Regulatory Risk:** Environmental and trade policies
        
        **Valuation Methodology:**
        - Project forward prices using commodity curves
        - Discount cash flows using risk-free rate (OIS)
        - Account for storage costs and convenience yield
        - Consider market-specific factors
        
        **Settlement:**
        - Cash settlement on payment dates
        - No physical delivery required
        - Mark-to-market between payments
        
        **Market-Specific Factors:**
        
        **Energy (Gas/Oil):** Storage costs, geopolitical risk, seasonal demand
        **Power:** Non-storability, peak/off-peak pricing, renewable integration
        **Agriculture:** Weather dependency, crop cycles, global trade
        **Metals:** Industrial demand, mining supply, monetary policy
        **Carbon:** Regulatory framework, auction mechanisms, policy changes
        """)
