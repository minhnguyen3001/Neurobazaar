from django.urls import path
from django.contrib import admin                                                                                                    
from home import views

urlpatterns = [
    path('', views.index, name='index'),
    path('login_register', views.login_register, name='login_register'),
    path('logout', views.logoutUser, name='logout'),
    path('workspaces/', views.workspaces, name='workspaces'),
    path('datasets/', views.datasets, name='datasets'),
    path('datasets/<uuid:dataset_id>/analysis/', views.dataset_analysis, name='dataset_analysis'),
    path('datasets/<uuid:dataset_id>/overview/', views.dataset_overview, name='dataset_overview'),
    path('datasets/<uuid:dataset_id>/compare/', views.dataset_compare, name='dataset_compare'),
    path('datasets/<uuid:dataset_id>/results/', views.dataset_results, name='dataset_results'),
    path('datasets/<uuid:dataset_id>/embedding/', views.dataset_embedding, name='dataset_embedding'),
    path('datastore/', views.datastore, name='datastore'),
]