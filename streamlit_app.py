import streamlit as st
import importlib
import inspect
import textwrap
import os
import glob
import sys
import subprocess
from datetime import datetime

def discover_swap_modules():
    """Automatically discover swap modules in the swaps folder"""
    swap_demos = {}
    
    
    # Get the directory where this script is located
    current_dir = os.path.dirname(os.path.abspath(__file__))
    swaps_dir = os.path.join(current_dir, "swaps")
    
    # Find all Python files in the swaps directory
    if os.path.exists(swaps_dir):
        python_files = glob.glob(os.path.join(swaps_dir, "*.py"))
        
        for file_path in python_files:
            filename = os.path.basename(file_path)
            
            # Skip __init__.py and other special files
            if filename.startswith("__") or filename.startswith("."):
                continue
            
            # Extract module name (without .py extension)
            module_name = filename[:-3]
            
            # Convert snake_case to Title Case for display
            display_name = module_name.replace("_", " ").title()
            
            # Create module path for import
            module_path = f"swaps.{module_name}"
            
            # Try to import the module to verify it has a run() function
            try:
                test_module = importlib.import_module(module_path)
                if hasattr(test_module, 'run') and callable(getattr(test_module, 'run')):
                    swap_demos[display_name] = module_path
            except Exception as e:
                st.warning(f"Could not load module {module_name}: {e}")
                continue
    
    return swap_demos

def main():
    st.set_page_config(
        page_title="Swap Pricing App",
        page_icon="💹",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.title("📈 Swap Pricing Models")
    st.markdown("---")

    # Sidebar navigation
    with st.sidebar:
        st.header("Choose a swap to price")
        
        # Automatically discover swap modules
        swap_demos = discover_swap_modules()
        
        # Fallback to manual mapping if auto-discovery fails
        if not swap_demos:
            swap_demos = {
                "Total Return Swap": "swaps.total_return_swap",
                "Interest Rate Swap": "swaps.interest_rate_swap",
                "Credit Default Swap": "swaps.credit_default_swap"
            }
            st.warning("Auto-discovery failed, using manual module mapping")

        selected_swap = st.selectbox(
            "Select swap type:",
            list(swap_demos.keys()),
            index=0
        )

        # Add curve update button section - moved to sidebar

        
        # Check if curves were updated today - moved before button
        today = datetime.now().strftime("%Y-%m-%d")
        update_key = f"curves_updated_{today}"
        
        if st.button("🔄 Update Curves", help="Fetch latest market data from external sources", use_container_width=True):
            try:
                # Path to update_curves.py - corrected path
                script_path = os.path.join(os.path.dirname(__file__), "ressources", "update_curves.py")
                
                if os.path.exists(script_path):
                    # Run the update script
                    with st.spinner("Updating market curves..."):
                        result = subprocess.run([sys.executable, script_path], 
                                              capture_output=True, text=True, timeout=300)
                    
                    if result.returncode == 0:
                        st.session_state[update_key] = True
                        st.success("✅ Curves updated!")
                        st.info("📊 Refresh to see updated data")
                        if result.stdout:
                            with st.expander("Update Log"):
                                st.text(result.stdout)
                    else:
                        st.error("❌ Update failed")
                        if result.stderr:
                            st.error(f"Error: {result.stderr}")
                else:
                    st.error("❌ update_curves.py not found")
                    st.error(f"Looking for: {script_path}")
                    
            except subprocess.TimeoutExpired:
                st.error("❌ Update timed out")
            except Exception as e:
                st.error(f"❌ An error occurred while updating curves: {str(e)}")
        
        # Status display
        if st.session_state.get(update_key, False):
            st.success(f"✅ Updated today ({today})")
        else:
            st.info("ℹ️ Not updated today")

    # Load and execute the selected module
    module_path = swap_demos[selected_swap]
    
    # Fallback to manual mapping if auto-discovery fails
    if not swap_demos:
        swap_demos = {
            "Total Return Swap": "swaps.total_return_swap",
            "Interest Rate Swap": "swaps.interest_rate_swap",
            "Credit Default Swap": "swaps.credit_default_swap"
        }
        st.warning("Auto-discovery failed, using manual module mapping")

    # Load and execute the selected module
    module_path = swap_demos[selected_swap]
    try:
        swap_module = importlib.import_module(module_path)
        
        # Execute the module's run function
        swap_module.run()

        # Show source code in expander
        try:
            sourcelines, _ = inspect.getsourcelines(swap_module.run)
            with st.expander("Source Code"):
                st.code(textwrap.dedent("".join(sourcelines)), language="python")
        except Exception as e:
            st.warning(f"Could not display source code: {e}")
            
    except Exception as e:
        st.error(f"Failed to load module '{selected_swap}': {e}")
        st.info("Please check that the module exists and has a `run()` function")

    with st.sidebar:
        st.markdown("---")
        
        # Module information
        if selected_swap in swap_demos:
            module_name = swap_demos[selected_swap].split('.')[-1]
            st.markdown(f"**Current Module:** `{module_name}.py`")
        
        st.markdown("---")
        st.markdown(
            '<p style="font-size: 0.85em;">Made by <strong>Jade & Noam</strong></p>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<p style="font-size: 0.85em;"><a href="https://github.com/" target="_blank">GitHub Repo</a></p>',
            unsafe_allow_html=True
        )
        

if __name__ == "__main__":
    main()