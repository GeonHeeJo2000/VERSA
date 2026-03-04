from setuptools import setup, find_packages

def get_package_dir():
    package_dir = {
        "datatools": "datatools",
        "model": "model",
        "src": "src",
        "application": "application",
    }
    return package_dir

def get_install_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as f:
        reqs = [x.strip() for x in f.read().splitlines()]
    reqs = [x for x in reqs if not x.startswith("#")]
    return reqs

# pip install -e .
setup(
    name="versa",
    version="0.1.0",
    package_dir=get_package_dir(),
    packages= list(get_package_dir().keys()),
    py_modules=["env"],
    author="geonhee",
    author_email='geonhee@uos.ac.kr',
    install_requires=get_install_requirements(),
    python_requires=">=3.9",
)
