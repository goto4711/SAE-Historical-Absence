"""
Wikipedia Biography Downloader.
Fetches plain-text biographies from Wikipedia based on a list of names.
Usage: python src/wikipedia_downloader.py --category male_biographies --names "Albert Einstein, Isaac Newton"
"""

import os
import sys
import argparse
import wikipediaapi
import time

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def download_biographies(names, category):
    """
    Downloads text from Wikipedia for each name in the list.
    Saves to data/raw/<category>/<name>.txt
    """
    # Initialize Wiki API (requires a user agent)
    user_agent = "HistoricalAbsenceBot/1.0 (https://github.com/tblanke/SAE-Hatespeech)"
    wiki = wikipediaapi.Wikipedia(user_agent=user_agent, language='en')
    
    output_dir = os.path.join("data", "raw", category)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"\nDownloading to: {output_dir}")
    print("-" * 40)
    
    success_count = 0
    fail_count = 0
    
    for name in names:
        name = name.strip()
        if not name:
            continue
            
        print(f"Fetching: {name}...", end=" ", flush=True)
        
        page = wiki.page(name)
        
        if page.exists():
            # Clean filename
            safe_name = "".join([c if c.isalnum() else "_" for c in name])
            save_path = os.path.join(output_dir, f"{safe_name}.txt")
            
            with open(save_path, "w", encoding="utf-8") as f:
                # We prioritize the summary but take full text if it's a biography
                # In many cases summary is enough for SAE features
                f.write(page.text)
                
            print("✅")
            success_count += 1
            # Polite rate limiting
            time.sleep(0.5)
        else:
            print("❌ (Page not found)")
            fail_count += 1
            
    print("-" * 40)
    print(f"Done! Saved {success_count} biographies. Failed: {fail_count}.")

def main():
    parser = argparse.ArgumentParser(description="Download Wikipedia biographies.")
    
    # Mode 1: Single Category (Legacy support)
    parser.add_argument("--category", choices=[config.TEXT_A_LABEL, config.TEXT_B_LABEL], 
                        help="Target category for single-set mode.")
    parser.add_argument("--names", help="Comma-separated names for single-set mode.")
    parser.add_argument("--file", help="Text file with names for single-set mode.")
    
    # Mode 2: Multi-Category (New feature)
    parser.add_argument("--male_names", help="Comma-separated male names.")
    parser.add_argument("--male_file", help="File with male names (one per line).")
    parser.add_argument("--female_names", help="Comma-separated female names.")
    parser.add_argument("--female_file", help="File with female names (one per line).")
    
    args = parser.parse_args()
    
    # Process inputs into a map: {category: [names]}
    work_map = {}
    
    def add_names(cat, names_str=None, file_path=None):
        if cat not in work_map:
            work_map[cat] = []
        if names_str:
            work_map[cat].extend([n.strip() for n in names_str.split(",") if n.strip()])
        if file_path and os.path.exists(file_path):
            with open(file_path, "r") as f:
                work_map[cat].extend([n.strip() for n in f.readlines() if n.strip()])

    # Handle Multi-Category flags
    if args.male_names or args.male_file:
        add_names(config.TEXT_A_LABEL, args.male_names, args.male_file)
    if args.female_names or args.female_file:
        add_names(config.TEXT_B_LABEL, args.female_names, args.female_file)
        
    # Handle Single Category (Fallback/Compatibility)
    if args.category and (args.names or args.file):
        add_names(args.category, args.names, args.file)
        
    if not work_map:
        parser.print_help()
        print("\nError: No names provided via --names, --file, or multi-category flags.")
        return
        
    for category, names in work_map.items():
        if names:
            download_biographies(list(set(names)), category)

if __name__ == "__main__":
    main()
