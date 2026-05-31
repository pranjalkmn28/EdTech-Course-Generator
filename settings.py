"""
settings.py — Minimal Django settings for the EdTech Course Generator.
No database — all processing is in-memory via LangGraph.
"""

import os

SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "dev-secret-key-change-in-prod")
DEBUG = True
ALLOWED_HOSTS = ["*"]

INSTALLED_APPS = [
    "django.contrib.contenttypes",
    "django.contrib.auth",
    "api",
]

MIDDLEWARE = [
    "django.middleware.common.CommonMiddleware",
    "api.middleware.CORSMiddleware",
]

ROOT_URLCONF = "urls"
DATABASES = {}
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
