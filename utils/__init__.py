def check_dir(dir, name):
    save_dir = dir / name
    while True:
        if not save_dir.exists():
            break
        else:
            if "_" in name:
                # Extract the current number from the directory name
                current_number = int(name.split("_")[1])
                
                # Increment the number by 1
                new_number = current_number + 1
                
                # Form the new directory name
                name = f"{name.split('_')[0]}_{new_number}"
                
                # Update the path with the new name
                save_dir = dir / name
            else:
                name = f"{name}_1"
                save_dir = dir / name
    
    # Create the directory
    save_dir.mkdir(parents=True)
    print(f"Save dir: {save_dir}")
    return str(save_dir)