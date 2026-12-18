"""
Quick test to verify all essential libraries are installed
"""

print("="*60)
print("Testing Essential Libraries Installation")
print("="*60)

success = True

# Test core libraries
libraries = [
    ("torch", "PyTorch"),
    ("torchaudio", "TorchAudio"),
    ("numpy", "NumPy"),
    ("pandas", "Pandas"),
    ("sklearn", "Scikit-learn"),
    ("librosa", "Librosa"),
    ("soundfile", "SoundFile"),
    ("matplotlib", "Matplotlib"),
    ("seaborn", "Seaborn"),
    ("yaml", "PyYAML"),
    ("tqdm", "TQDM"),
]

for module, name in libraries:
    try:
        exec(f"import {module}")
        version = eval(f"{module}.__version__")
        print(f"✅ {name:20} - v{version}")
    except Exception as e:
        print(f"❌ {name:20} - FAILED: {e}")
        success = False

print("\n" + "="*60)

if success:
    print("🎉 All essential libraries installed successfully!")
    print("✅ You're ready to download datasets and train models!")
    print("\nNext step:")
    print("   python src/data/download_datasets.py")
else:
    print("⚠️  Some libraries failed to install")
    print("Please check errors above")

print("="*60)
