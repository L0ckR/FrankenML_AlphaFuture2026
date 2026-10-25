from pathlib import Path
from frankenml_worker import main
main(Path(__file__).with_name('request.json'))
