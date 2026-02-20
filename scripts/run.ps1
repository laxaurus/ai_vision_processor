# Run the API server with proper Python path

$env:PYTHONPATH = "src;$env:PYTHONPATH"
Get-Content .env | ForEach-Object {
    if ($_ -match '^([^#][^=]*)=(.*)$') {
        [Environment]::SetEnvironmentVariable($matches[1], $matches[2])
    }
}

python start_server.py
